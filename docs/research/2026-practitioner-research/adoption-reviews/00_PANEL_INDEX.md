# USER ADOPTION PANEL — Master Index
**Date:** 2026-12-12 · **Phase:** Post-implementation adoption validation
**Question:** Would real senior practitioners use AgentML Studio in their day-to-day work — and why / why not?

## Panel Design

Six senior personas, each evaluating the ACTUAL merged codebase (1,492 tests green, all 3 waves shipped). Each persona must:
1. Map their realistic day/week/sprint onto verified product features (cite file:line)
2. Give feature-by-feature verdicts: DAILY USE / OCCASIONAL / TRY-ONCE / WOULDN'T
3. Name dealbreakers, switching costs vs their current stack, and the week-1 kill test
4. Reality-check the research corpus's claims against their lived experience
5. Verify before claiming missing (grep the code) — [SPECULATION]/[UNVERIFIED] discipline enforced
6. End with ADOPT / PILOT (scope) / PASS + the single change that would flip it

## Roster

| # | Persona | World | Status |
|---|---|---|---|
| P1 | Senior DS — regulated US bank (12 yrs, SR 11-7 model risk, scorecards) | Banking MRM; validators reject hand-wavy tooling | ✅ **PILOT** (deterministic-only CLI scope; dealbreaker = data layer/volume; flip = warehouse gate pushdown, 2nd = validator Excel/Word export) |
| P2 | Senior MLE — B2B SaaS scale-up (10 yrs, weekly deploys, 2M rows/day) | MLflow/dbt/Snowflake/Evidently stack; data-incident on-call | ✅ **PILOT** (scoped hard: hygiene layer only; THE gap = training-serving skew, 80% primitives exist; flip = serving-path wiring) |
| P3 | Staff Data Engineer — enterprise (11 yrs, 800 dbt models, GE died quietly) | dbt+Snowflake+Airflow; hardest sell in the building | ✅ **PILOT** (landing zone + curated snapshots; found the missing file→v2 CLI seam + --replace data-wipe hazard; flip = warehouse-side drift engine) |
| P4 | Senior DS — clinical/healthcare research (9 yrs, EHR cohorts, 45 CFR) | Stats-first culture; calibration + sample-size fights; small-n | ✅ **PILOT** (validation auditor + cohort QC + xlsx; modeling stays in R; flip = development-side pmsampsize) |
| P5 | Senior Analytics Engineer — 200-person manufacturer, solo data team (7 yrs) | SAP→Excel stack; 60-100 manual hrs/month; CFO in Excel | ✅ **PILOT** (dupes+harness+explain via 2-script shim; CONFIRMED P3's gap: no CLI --append/--sheet; "without the 2 CLI fixes it's worth $0 as a product"; flip = `ingest --append` + fan-out) |
| P6 | Independent ML Consultant (14 yrs, fractional Head of DS × 3 clients) | Time-to-first-value, security reviews, pricing logic, tool mortality | ✅ **fintech: ADOPT · retailer: PILOT · health-tech: gated PILOT** (1st ADOPT of the panel; kill risk = distribution not features; flip = PyPI/SBOM/support pack) |

## Deliverables
- P1..P6 reports (saved as they return)
- 99_ADOPTION_SYNTHESIS.md — cross-persona verdicts, blocker taxonomy, validated differentiators, adoption archetypes, and the "what would flip each PASS" list
