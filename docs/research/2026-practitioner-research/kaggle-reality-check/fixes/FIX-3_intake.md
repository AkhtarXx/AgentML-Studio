# FIX-3 — KC2 Intake/UX Fix Batch (unnamed columns, sentinel wiring, identifier-tag rule)
**Agent:** FIX-3 implementer · **Session:** ses_d9940b146ffeTApdQV0K7QCTy
**Worktree:** `fix-ingest` · **Commit:** `8c15dd5` "Competition fix wave 1: unnamed-column auto-naming, numeric-sentinel suggestion wiring, identifier-tag cardinality rule" — 6 files, +898/−20 (no push, no merge)
**Status:** ✅ COMPLETE — real raw cs-training.csv now ingests AND splits with exit 0, zero external fixes

---

## Fix 1 — Unnamed-column auto-naming at ingest (KC2 §3.4)

**Files:** `studio/datalake.py` (ingest path), `studio/cli.py` (15 lines — strictly required for the ingest-output note).
**Behavior:** empty/whitespace/BOM-only header cells get deterministic names (first → `row_id`, later → `column_<position>`, collision → `_2` suffix). Recorded in **four** surfaces: profile metadata `lake_auto_named_columns`; a finding-shaped record `ingest_unnamed_columns_auto_named` in `ingest_scan.json`; a lineage entry `ingest_auto_name_columns` (params carry each rename; deliberately **no content hashes** so run-card/row-fate version attribution stays action-only — verified: v2 of the real GMSC still attributes to `sentinel_to_null`); and a CLI note + dictionary domain-note.
**Acceptance (real file, 7,565,049 bytes from `jxchen/Kaggle`):** raw `cs-training.csv` ingested (150,000×12, banking/credit_risk_and_default, note `unnamed column at position 1 auto-named 'row_id'`) and `prep split` returned **exit 0, 120,000/30,000** — no external fix. Data bytes unchanged.

## Fix 2 — Numeric-sentinel → suggestion wiring (KC2 §3.3)

**File:** `studio/prep_session.py` (new `_numeric_sentinel_suggestions`, constants mirroring banking's BNK-FIND-07 issue-kind families).
**Behavior:** (a) `core_stat_sentinel_numeric_columns` → suggestion with the dominant value; (b) any domain finding whose `recommended_action` mentions sentinels **and** null/NaN → parse per-column issue strings, keep only sentinel-kind issues, and scan the **full stored version** for the detected values. The full-version scan is the key subtlety: the finding's 10k sample shows `values=[98.0]` (the 5 rows holding 96 sit outside it — KC2 §3.1), but the suggestion pre-fills exactly what KC2 typed by hand.
**Acceptance:** `prep suggest gmsc` proposes **`{"sentinals": [96, 98], "columns": [NumberOfTime30-59DaysPastDueNotWorse, NumberOfTimes90DaysLate, NumberOfTime60-89DaysPastDueNotWorse]}`** — exactly KC2's manual apply. Applied first try: not blocked, v2 saved, 150,000→150,000. Re-harness on v2 reproduces KC2 §3.6: BNK-FIND-07's issues list now contains only the RUOL extreme-utilization entry, collinearity dropped warning→insight.

## Fix 3 — Identifier-tag cardinality rule (KC2 §3.3)

**File:** `libs/harness_core/profiler.py` (profiler located here — within ownership; `trainer/sota_stats`, `orchestrator_service`, `accounting_harness` untouched, read-only).
**Behavior:** the name-evidenced `identifier` **semantic tag** now also requires identifier-shaped data: ≥90% distinct of non-null values once a column has ≥20 values; below 20 values (or empty columns) name evidence stands.
**Acceptance:** on the real GMSC the five count columns carry **no** tags (misfire gone); `row_id` correctly tagged identifier; **no group-split suggestion references them** (post-fix GMSC has *no* split suggestion at all — `row_id` is consumed by the what_to_ignore leakage guidance first). Ames regression: `train.csv` ingests identically (1460×81, no auto-names), split **byte-identical** to KC1 — 1168/292, manifest hash `59fa43fd` (KC1's recorded value); `Id` stays dtype+tag `identifier`, 1460/1460 unique.

## Tests & counts

- New file `tests/test_kc2_intake_fixes.py` — 8 tests, all citing KC2 sections: raw-file ingest+split+finding+lineage, determinism/collision/BOM variants, CLI note + dictionary, tag rule (both directions), small-n/empty name-evidence, real-flow BNK-FIND-07 wiring + first-try apply + no re-propose on v2, sample-miss value recovery (crafted harness), core numeric screen wiring + target exclusion.
- **XML counts: baseline 1492/0 failures/12 skipped → after 1500/0/0/12 (+8, exactly the new file).** No pinned updates needed.

## Honest deviations & disclosures

1. **Identifier *dtype* inference intentionally untouched** — the gate applies to the semantic tag only. Id-*named* low-cardinality columns keep dtype `identifier`, which is what every dtype-or-tag consumer (entity-panel detection, PK findings, EDA entity, orchestrator `id_cols`) keys on; repeated entities (e.g. 600-customer/6000-row `customer_id` at 10% unique) keep all their role behavior, and only the name-token misfire class (numeric dtype + weak name token, i.e. the GMSC counts) loses the tag.
2. **Small-n fallback (<20 non-null values) added** to the "≥90-95% unique" rule: with 2 rows, shape is unmeasurable, and the pinned `test_pk_duplicate_findings_keys_on_profiler_identifier_tags` fixture (2-row duplicated `customer_id`) plus every tiny harness fixture relies on name evidence. GMSC (150k rows) far above threshold; acceptance unaffected.
3. **`.gitignore` +6 lines** (`data/`, `baseline.xml`, `r.xml`) — matches the repo's existing downloaded-benchmark-data ignore convention so the 7.5MB acceptance download and lake stay in the worktree (inspectable) but out of the commit.
4. **Pre-existing duplicate-empty-header collapse** (in `libs/harness_core/tabular_io._row_dict` — outside ownership, not touched): two header cells with the *identical* empty string collapse to one dict key before ingest; the stored version keeps both auto-named columns schema-truthfully. Documented in the helper docstring; single-unnamed-cell files (the GMSC case) unaffected.
5. **`prep apply` on the CLI hit PowerShell JSON-quoting** (shell artifact, not a tool issue); the acceptance apply ran through the identical `PrepSession.apply` code path in a scratch script under `data/` (kept locally, ignored).
6. **Baseline-run caveat:** the baseline suite launched moments before the first edit landed; its result (1492/0/12) matches the previous wave's committed green record, and the post-change run (1500/0/12) is the authoritative green.
7. **Bonus fixed by the tag rule:** `NumberOfOpenCreditLinesAndLoans` (also 'number'-tokened, not in KC2's five) loses the misfired tag too, and the five columns re-enter the core numeric sentinel screen (verified silent on GMSC: dominant value 0.0, excluded by design).
