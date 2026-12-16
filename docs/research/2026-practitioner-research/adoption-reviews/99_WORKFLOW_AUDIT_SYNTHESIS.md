# 99_WORKFLOW_AUDIT_SYNTHESIS — The Three-Senior Day-One Audit (Panel 3, Dec 16)
**Panel:** Senior DS (14y credit-risk, Snowflake/dbt) · Senior MLE (12y Databricks/Spark) · Senior Analyst (11y viz-first) — each audited the intake flow against their REAL day-one, with file:line verification of every claim.
**Trigger:** Product owner: "I think something is missing in our steps when we receive a dataset." — CONFIRMED, three ways, independently.

## The convergent verdict (all three, independently)

> **The plumbing (screens, guardrails, lineage, replay) is ahead of anything they'd build themselves — the SHAPE is wrong.** The flow is pipeline-shaped; a senior's day-one is a LOOP. The tool answers "is this data safe?" before it ever answers "what IS this data?" — and the seeing/understanding layer that exists (explore(), charts, WoE math) is BOLTED ON, NOT WIRED IN.

## The 8 redefined-flow gaps (all three experts' findings, merged + priced)

| # | Gap | Evidence (verified) | Pain class | Fix cost |
|---|---|---|---|---|
| 1 | **ORIENT step missing from CLI** — `eda.py::explore()` (grain, keys, entity, time span, target signals + leak flags, conflicting labels, monthly jumps) is API/MCP-only; `studio.cli explore` = "invalid choice" | DS ran it; Analyst confirmed; the flow jumps ingest→check | **Blocker** (DS+Analyst) | CHEAP: one CLI subcommand |
| 2 | **THE LOOP gap** — no fast "target rate by X?" interrogation; `rate_by --by --bins --time` doesn't exist; chart takes only a dataset NAME; sql results can't be charted; time_series plots RAW rows (1M-point hairballs) | DS: "~30 iterations/day-one, each broken"; Analyst: "the dashboard led with raw-row noise I couldn't read" | **Blocker** (all three) | MEDIUM |
| 3 | **Charts bolted on, not wired in** — 8 senior-grade kinds exist (Vega-Lite, replayable specs, honest caveats) but the campaign's own end-to-end script calls `chart` ZERO times; no visual artifact is EVER stored; findings are prose; the WoE curve the banking engine COMPUTES is never SHOWN | Analyst ran charts on fixtures: caught a sentinel the screens missed (the Porto −1 family, live); MLE: chart path = the 178GB get_rows wall class | **Blocker** (Analyst), medium (DS) | CHEAP-MEDIUM: wiring + 3 kinds (feature_vs_target, compare, agg_time_series) + sample/DuckDB compute path |
| 4 | **Dictionary IMPORT** — generate-only; suggest itself says "ask for a data dictionary instead of guessing" with nowhere to register the answer | `prep_session.py:41-44` | Blocker for warehouse teams (DS) | CHEAP |
| 5 | **Iteration engine at scale** — prep apply = ~3h at 307k (KC2w5 measured), hours at 45.84M; executor materializes + double-harness per apply; "at scale the guardrails attach to the ONE phase where leakage doesn't hide" | MLE: THE blocker, measured 3 ways; converges with P3's DuckDB flip + P2's serving flip | **Blocker** (MLE) | BIG: DuckDB-pushdown apply |
| 6 | **Sampling plane** — no in-lake registered stratified samples; rungs = head-cap re-ingests of an 11.19GB file; Criteo survived on i.i.d. order | MLE: "time-sorted warehouse extracts would not survive" | Blocker at scale (MLE) | MEDIUM |
| 7 | **Budget default honesty** — default 10s + silent tier downgrade = "a trap for newcomers" (KC12b: −0.036 AUC silently) | MLE: upgrades P2's quibble to blocker | Blocker (MLE) | CHEAP: scale default + loud top-of-report disclosure |
| 8 | **Aggregate-first viz at scale** — charts must consume sql/DuckDB output, never get_rows; the engine (Parquet sidecar) exists, unwired | MLE + Analyst converge | Blocker at 50M (both) | MEDIUM |

**Praised, unchanged, do-not-touch (unanimous):** the hygiene/leakage/sentinel screens ("best in the industry, do not soften" — DS), the split manifests/replay/ledger discipline ("production-grade already" — MLE), the honest wall documentation ("that transparency is rare and valuable" — DS), bitemporal relate ("the correct 80% of feature-store join semantics" — MLE).

## The verdict moves (historic)

- **MLE batch persona: PILOT → ADOPT** for governed batch baselines + drift CI in pre-prod (capped by the iteration engine) — **the campaign's first ADOPT-tier verdict**
- DS: meets him AFTER day-one unless warehouse pushdown + Orient + Interrogate land (then "the first thing I open")
- Analyst: "the cheapest gap on their board — the engine exists, the math exists, what's missing is WIRING"

## The redefined intake flow (merged from three step-lists)

1. **Register** — ingest as-is + **import the dictionary** (dbt manifest/CSV) + contract validation at ingest
2. **Orient** (NEW CLI STEP) — `explore` command: grain/keys/entity/time/target signals/leak flags → "here are 5 things to look at"
3. **Interrogate** (NEW LOOP) — `rate_by --by col --bins 10 --time month`; chart-a-query; per-dataset questions log; **auto-emit profile_dashboard at ingest** + finding→chart links
4. **See** — 3 new chart kinds (feature_vs_target, compare/overlay, agg_time_series) on the sample/DuckDB path
5. **Gate** — `check` as-is (unanimous: crown jewel)
6. **Repair** — prep as-is but AFTER understanding; before/after overlays per apply
7. **Sample** (NEW PLANE) — registered stratified samples as versions, provenance-recorded
8. **Prove the split** — + rate-per-time-bucket sanity view, train/test shading
9. **Baseline** — zero-ceremony `train NAME --target X` default; manifest config = pro path
10. **Record** — verify/runcard/eval-claims/explain as-is (the differentiator)
11. **Iterate AT SCALE** — DuckDB-pushdown apply (the three-persona converged flip)
12. **Serve batch** — predict + monitor + warehouse-sync --watch (MLE: "most of my shop's serving")

## Wave-12 pricing (the cheap-first order)

**Cheap (days, high-leverage):** #1 explore CLI · #4 dictionary import · #7 budget-honest default · #3 wiring (auto-emit + finding→chart + 3 kinds on sample path)
**Medium:** #2 the Interrogate loop · #6 sampling plane · #8 chart-from-query
**Big (the converged flip):** #5 DuckDB-pushdown iteration engine — P1+P2+P3+MLE all point here; it is the product's single highest-leverage investment
