# Fix Wave 3 — SCREENS Batch Report (string-label bug, tagging, dup-stability, target-identity, entity guard + null-share)
**Agent:** FIX-5 implementer · **Session:** ses_d96e89dc2ffeq6qhzj40U51ikj
**Worktree:** `fix3-screens` · **Commit:** `aea1941` on base `9139c7b` — worktree clean, no push, no merge.
**Status:** ✅ COMPLETE — suite 1536 → **1564 (+28), 0 failures**, zero pre-existing pins changed.

**Files touched (ownership respected):** `libs/harness_core/sota_stats.py` (+497), `libs/harness_core/profiler.py` (+48), new `tests/test_fix_wave3_screens.py` (28 tests).

---

## Fix 1 — string-label target screens (the 3× campaign bug)
**Where:** new `_binary_target_levels`/`_binary_level_polarity` + rewritten `_extract_numeric_series` (sota_stats). ANY 2-valued target column encoded 0/1 deterministically (sorted level order; `_BINARY_POSITIVE/NEGATIVE` vocab kept as orientation hint only); 2-valued integer levels ({-1,1}, {0,2}, {1,2}) normalized too.
**Acceptance measured:** the Higgs Weight oracle now fires **CRITICAL `core_stat_target_leakage_auroc` with AUROC 0.0 on 's'/'b' labels, byte-identical to the 0/1 counterfactual** (asserted metric_value equality). End-to-end CLI on a 120-row 's'/'b' CSV: **exit 2, "Weight: alone predicts the label (AUROC 0.0); likely leakage"** — the pre-fix run blessed Weight as safe. Collinearity-vs-target (r=-0.984 suspect) and TE-fingerprint now run on string labels (both pinned). GMSC numeric 0/1 pin: int/float/'0'-'1' targets produce identical findings.
**Deviation found & fixed during work:** first sorted-order mapping was inverted (smoke test caught AUROC 1.0 instead of KC6's measured 0.0); corrected so first-sorted→0 (b→0, s→1).

## Fix 2 — value-driven identifier tagging (profiler)
**Where:** `_infer_semantic_tags` new branch: string-dtype columns with ≥90% distinct of ≥20 non-null values get the identifier tag; name-evidence stands below 20 values; numeric columns untouched.
**Acceptance measured:** Titanic-shaped 891-row fixture — Name tagged `identifier`; **dup screen now fires 127/891 duplicate rows with 16 conflicting-label groups (KC6's exact measurement: 193−66=127, 16 conflicting)**; through `check`: Name in identifiers, blocked, out of safe features. Ticket (~77%) and Cabin (~72% of non-null) stay untagged below the 90% bar — documented non-targets.
**Deviation found & fixed during work:** first version fired below 20 values via `_identifier_shaped`'s small-n `True` (own test caught: 6 unique names got tagged); explicit ≥20-value floor added.

## Fix 3 — dup-key stability at both extremes
**Where:** section 8 + `_DUPLICATE_MIN_KEYED_COLUMNS=2`; below 2 surviving non-ID/non-target key columns the screen falls back to the full-row-minus-target key, disclosed via `key_mode` + honest note in the finding.
**Acceptance measured:** order_products-like fixture (verified zero (order_id, product_id) dups): **zero duplicate findings** (pre-fix would storm); Santander-style 60/184 catches still fire in `identifier_excluded` mode; fallback still catches real full-row duplicates (10/110) with "insufficient non-ID columns for the identity key". Both directions pinned.
**Deviation (disclosed):** "stay silent with honest note" implemented as note-rides-the-finding; no standalone note-finding when silent (avoids per-check noise on transactional tables).

## Fix 4 — target-identity datetime leak screen (new)
**Where:** section 4d + `_parse_datetime_epoch` (fixed-epoch, no local-tz dependence); regression targets only, ≥30 aligned rows, |r|≥0.999 vs each datetime column raw value and every pair difference; warning severity.
**Acceptance measured:** taxi-like fixture fires `core_stat_target_identity_datetime_leak` **naming dropoff_datetime** (identity "trip_duration ~= dropoff_datetime - pickup_datetime", r=-1.0); uncorrelated-datetimes, no-datetime, and binary-target controls silent; 30-row guard pinned.

## Fix 5 — entity guard + target-null-share screen
**5a:** `detect_entity_panel_columns` requires ≥5 distinct entities and ≥1.2 rows/entity. Measured: vendor_id-2-values silent; 4 entities silent / exactly 5 fire (hospital pin intact); patient pins unchanged. **Shared-rule note:** the guard also flows to `/verify` split-claim checks and `entity_overlap_warning` (one rule, two consumers) — a row-split claim over a 2-value column is now `unverifiable` instead of `rejected` (KC7-correct direction).
**5b:** new `core_stat_target_null_share` (warning >20%, critical >50%). Measured: HHP-like log(x)-destroyed target (84.21% null) fires **critical** naming DaysInHospital with the transform-destruction message and log1p advice; 25%-null warning tier, clean-target and feature-null-only controls behave as specified.
**Deviations (disclosed):** `DomainFinding` has no "blocker" tier — the screen tops out at critical and **leads the check output** (verified end-to-end: CRITICAL headline on the KC4-shaped CSV), but on general-routed data exit stays 0 because findings can't flip `report.ok`; that wiring lives in trainer.py (FIX-4's ownership). 5a's "≥1.2" taken literally from the brief; the pinned real panels clear it by 5×.

**Determinism:** no RNG anywhere in new code; byte-identical replay pinned for Titanic and taxi fixtures.
