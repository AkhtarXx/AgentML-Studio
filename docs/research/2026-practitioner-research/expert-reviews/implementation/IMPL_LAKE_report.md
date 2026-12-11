# Wave 0 Lake/Security Batch — Final Report
**Agent:** Lake/Security implementer · **Session:** ses_d9b2a3c9dffePL9fZD2c8A7Zey
**Worktree:** `C:\Users\hp\.local\share\opencode\worktree\e8bf76\impl-lake` · **Commit:** `21111b0` — *Wave 0 lake/security batch: SSRF IP pinning, verify_report version param, run cards, deps fingerprint* — 6 files changed, +1228/−13. Not pushed, not merged; main checkout untouched.
**Status:** ✅ COMPLETE — all 4 items implemented, tested, committed

---

## Test-run summary

| Run | Result |
|---|---|
| BEFORE (4 focused files: studio_security, studio_lake, studio_mcp_cli, exporters) | **97 passed, 1 skipped** |
| AFTER — focused set + lineage/executor/pii (7 files) | **156 passed, 1 skipped** |
| AFTER — full suite `pytest` (repo's documented command) | **1189 passed, 12 skipped, 0 failed** (4:01) |

1201 collected = 1180 baseline (README badge) + 21 new tests. **Honest caveat:** the *first* full-suite run showed 3 `test_studio_security` failures caused by editing `datalake.py`/`mcp_server.py` docstrings **while pytest was mid-run** (stale `inspect.getsource` line offsets — those tests slice source by import-time line numbers). Clean re-run on a stable tree: all green, verified twice.

---

## Item 1 — SSRF IP pinning ✅

**Files:** `studio/datalake.py` — `_pinned_dns()` contextmanager (L266), `check_public_url` docstring updated (L332, the old rebind-window caveat now states the pin), `register_url` wraps the download (L1301).

**Design constraint discovered:** `register_url`'s call shape is pinned byte-for-byte by the security suite (`count("tabular_io.download(")==1`, `"check_url=check_public_url"`, and `"\n            url, str(local_path)"` at 12-space indent — tests/test_studio_security.py L417-436), and `libs/harness_core/tabular_io.py` is outside this ownership, so the pin intercepts at the one stdlib seam reachable from the owned files: `socket.getaddrinfo` during the download window. First resolution per host (the validation call) is recorded; connect-time lookups are served the validated **addresses** while Host header/SNI keep the hostname (the stdlib client still connects by name). Redirect hops re-run `check_url` per hop (existing wiring): new host → resolve+validate+pin fresh; same host → re-validate pinned addresses. One subtlety caught in review: validation resolves with `service=None` (sockaddr port 0), so served pins rewrite the **port** to the caller's (otherwise every real download would dial port 0).

**Tests added (5, tests/test_wave0_lake.py):** rebinding e2e — resolver answers public on the validation query, private afterwards; patched `HTTPConnection.connect` resolves-then-refuses; assert the rebind resolver was consulted exactly once and connect targets were only the validated public IP. Plus pin/restore, per-hop revalidation + private-target refusal, restore-on-exception, unrelated-host fallthrough.

**Acceptance:** existing SSRF tests green (all 7 attack classes, incl. the pinned-source greps) ✅; DNS-rebinding test added, request can only reach the validated IP ✅. **Honest scope note:** the patch is process-global for the download window (documented in the docstring) — the price of not touching `tabular_io.py`.

## Item 2 — verify_report version parameter ✅

**Files:** `studio/mcp_server.py` — `StudioTools.verify_report(name, claims, version=None)` (L425), threads `version` into `run_harness(name, version=…)` **and** `get_rows(name, version)`; `_tool_verify_report` parses it and maps `ValueError`→`ToolArgumentError` (-32602, L1157); tool schema advertises optional `version` (required stays `["name","claims"]`); `studio/cli.py` — `verify --version N`.

**No change to verification.py, deliberately:** `VerifyAgentReportRequest` has `extra="allow"`, and nothing in `verification.py`/`orchestrator.py` consumes a version (orchestrator.py outside ownership). Adding a dead schema field would advertise POST /verify behavior that doesn't exist — reported rather than forced.

**Tests added (4):** v3's `row_count=6` verified against stored v3 while the lake is at v4; `row_count=11` against v3 **rejected** (proof v3's rows were the target); no-version and `version=None` byte-equal to the old latest-version behavior; the pinned version's run is the save-seeded, engine-fingerprint-verified cache row; unknown version → `ToolArgumentError`.

**Acceptance:** intermediate-version claim ✅; default unchanged ✅; "hash verification still applies" — implemented as the engine-fingerprint gate on the versioned runs-cache load, which is the hash verification the versioned-load path actually has. **Contradiction found (reported, not papered over):** there is no content-hash verification on row loads, and `verify_data_integrity` **false-positives on pristine applies** — root-caused to documented CSV-roundtrip lossiness: `sentinel_to_null` hands the lake a string column (`'600'`) that reads back typed (`600`), so `content_hash(get_rows(...)) ≠ content_hash_out` even untampered (its own docstring hedges "tampering OR CSV-roundtrip lossiness"; the function has zero test coverage). A live content-hash check on load would false-positive on every applied version, so it was NOT added; a real fix means changing the executor's hash recording (`studio/executor.py`, not an owned file).

## Item 3 — Run cards ✅

**Files:** NEW `studio/run_card.py` (`build_run_card` L110, `render_markdown` L231, `sidecar_paths` L77); `studio/datalake.py` — hook after `_store_version` commits (L1161-1168, card failure can never fail the save), `_write_run_card` (L1182), `_version_row_counts` (L493), storage-layout docstring updated; `studio/cli.py` — `runcard NAME [--version N]` subcommand (L1688, handler L1130) printing markdown so stdout == sidecar bytes; `--json` prints the card dict.

**Two implementation discoveries:** (a) the guarded executor appends the lineage entry **after** `save_version` returns, so the card written at save time saw no lineage — fixed by refreshing the latest version's card in `append_lineage` (L1638-1648) when an allowed+hashed entry lands; (b) the lake stores **no** data-level compare artifact (`compare_versions` computes on demand, never persists), so `drift_vs_previous` is the producing entry's recorded harness diff (`gate_diff`/`findings_diff`) — honestly labeled, never fabricated.

**Determinism:** sorted gate ids, severity-ranked findings, lineage-order actions scoped to the version's producing entry ((N−1)-th allowed entry — same mapping `verify_data_integrity` uses), canonical params encoding, **no timestamps** (asserted recursively: no `*_at` keys anywhere), ASCII-only markdown (Windows-redirect-safe), content hash computed over read-back rows with the lineage canonical encoder (documented that it can differ from `content_hash_out` by the lossiness above).

**Tests added (8):** sidecars exist per save with gates **verified equal to the sqlite-cached run's** pass/fail ids for that version, actions/drift from lineage (incl. blocked attempts staying in history without shifting the producing mapping), byte-identical regeneration including after the lake advances, timestamp-free cards, missing-cache honest note, version validation, split-manifest lineage, CLI stdout == sidecar bytes (default + `--version` + `--json`).

**Acceptance:** save → sidecar ✅; byte-identical regeneration ✅; `studio runcard` matches sidecar ✅; card vs sqlite-cached gates ✅.

## Item 4 — engine_fingerprint dependency stamping ✅

**Files:** `studio/datalake.py` — `_FINGERPRINT_DEPENDENCIES` (L154: duckdb, lightgbm, numpy, pandas, scikit-learn — sorted, present-ones-only via `importlib.metadata`, absent extras skipped), local helper `_dependency_versions` (L160 — kept LOCAL per spec; trainer's parallel stamping untouched), `_engine_fingerprint` (L179) folding `dep:{name}=={version}` into the digest, with the docstring documenting that changing dependency versions invalidates the runs cache **once** — the cache working as designed (MLEModernizer 26%-reproducibility finding cited).

**Tests added (4):** changed dep version ⇒ changed fingerprint; present-ones-only + sorted; absent extras skipped (still fingerprints); **invalidation-once path exercised**: cached `True` → dep change → cached `False` (re-run) → cached `True` (re-cached).

**Acceptance:** all ✅. Existing fingerprint/runs-cache tests green. Note: every existing lake's runs cache invalidates once after this upgrade regardless (the digest now includes dep lines even at unchanged versions) — the documented once-only cost.

---

## Line-number drift vs the spec (all in `studio/datalake.py` unless noted)

| Spec anchor | Spec lines | Actual now | Drift cause |
|---|---|---|---|
| engine_fingerprint | 151-159 | 179-207 | deps helper inserted above |
| check_public_url | 221-250 | 332-361 | same |
| _store_version | 958-1046 | 1082-1199 | same + run-card hook |
| save_version | 1346 | 1504 | same |
| dictionary() | 1398-1464 | 1556-1622 | same |
| verify_report (mcp_server.py) | 425-446 | 425-456 | unchanged start |
| tool annotations (mcp_server.py) | 809-827 | 824-842 | schema insert above |
| force-gating (mcp_server.py) | 1096-1114 | 1109-1127 | verify_report wrapper below |
| metric registry / split_procedure (verification.py) | 262-305 / 421-464 | **unmodified** | no change needed |

## Contradictions & unfinished

Reported honestly: (1) `verify_data_integrity` content-hash false positives on pristine applies (pre-existing, untested — the "hash-verified load path" premise is overstated; not forced); (2) `tabular_io.py` outside ownership ⇒ resolver-seam pinning + the one-line `with` forced by the byte-pinned call shape (commented in code); (3) no dead `version` field added to verification.py's schema. **Nothing unfinished** — all four items implemented, tested, and committed.
