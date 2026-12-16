# WAVE 12 PLAN — The Loop-First Intake (Panel-3-directed, product-owner-mandated)
**Date:** 2026-12-16 · **Directives (product owner, verbatim intent):** (1) "It's not a pipeline — it's a LOOP (EDA, visualization, feature engineering, back and forth)"; (2) "Every big update → ask all the experts about the steps" (STANDING RULE); (3) "When a dataset comes: FIRST preprocessing + EDA — what are the BEST things to do in that part?"; (4) "Understand the GOAL of the person with the data — what they want to achieve, what's achievable with this data"; (5) "Feature engineering is THE most important thing (encoding, one-hot, making data ready)"; (6) "Ask experts, look for studies, papers, real examples, real datasets, real notebooks — how the experts did it, then we do the same."

## The three law-upgrades this wave
- **PANEL CADENCE (standing rule):** every merged wave with user-facing flow changes gets a senior-panel audit before the next wave (the Panel-3 model: day-one walkthroughs + file:line verification)
- **RESEARCH-FIRST for EDA/FE:** the same [V]-discipline (year + URL + verbatim ≤25 words) that governs competition anchors now governs TECHNIQUE choices: papers + studies + real notebooks, then build
- **GOAL-FIRST intake:** a new step before preprocessing — elicit the intent (what does the owner want?) + feasibility (what IS achievable given this data?) — the panel never covered this; the owner saw it first

## The wave structure (2 research + 2 build, parallel)

### W12-R1 — EDA & Preprocessing Research (agent)
Papers + studies + real notebooks on day-one EDA best practice: what the best practitioners actually look at (distributions, missingness patterns/MNAR, target-first, grain/keys), automated EDA tools (ydata-profiling, dataprep, sweetviz — what they choose to show and why), preprocessing orderings (clean→encode→split vs split-first), and the goal/intent-elicitation question (how platforms & consultants frame "what do you want to achieve" — feasibility-from-data). Deliverable: a research doc with [V] sources + a recommended Orient/Interrogate surface for OUR tool. Our own evidence joins in: eda.py already computes the right numbers (MNAR AUROC, monthly jumps) — the research tells us what to SHOW.

### W12-R2 — Feature Engineering & Encoding Research (agent)
The owner's #1: papers + winner notebooks on encoding choices — one-hot vs native-categorical vs target (OOF) vs frequency encoding: WHEN each wins (cardinality regimes, GBDT vs linear), with real notebook evidence (Kaggle winner notebooks + our own campaign measurements: native won Criteo/Pump-it-Up; one-hot won Porto capacity; KC12c's "the encoding family that wins the last 2-3%"). Missing: target(OOF)/frequency/interaction/scaling actions in our vocabulary (MLE-verified absent). Deliverable: a research doc + the ranked vocabulary additions with evidence per encoding.

### W12-B1 — Orient + Dictionary + Goal (build)
The cheap-first Panel-3 items: (1) `studio.cli explore` subcommand exposing eda.py's day-one checklist (grain/keys/entity/time/target signals/leak flags + "here are 5 things to look at"); (2) dictionary IMPORT (dbt manifest/CSV/inline) at ingest + findings citing user definitions; (3) the GOAL step: `studio.cli goal` (or ingest flag) — intent elicitation (task/metric/constraints) + auto-feasibility from explore's stats (what the data supports), recorded in the run card.

### W12-B2 — Budget-Honest Default + Chart Wiring (build)
(1) budget_seconds default scales with row-count (no more silent tier traps — KC12b's −0.036 lesson; loud top-of-report disclosure on any downgrade); (2) chart wiring: auto-emit profile_dashboard as a version sidecar at ingest + finding→chart links (affected_columns) + the 3 new kinds on the sample/DuckDB path (feature_vs_target, compare, agg_time_series).

### Then (W12-C, after research lands): the FE vocabulary batch
Target(OOF) encoding, frequency encoding, interactions — the research (R2) prices what to build and in what order.

## Standing rules (recorded)
- Every merged wave with flow changes → senior-panel audit (Panel-3 model) before the next wave
- Research-first: technique choices need [V] sources (papers/notebooks) like competition anchors
- The loop shape: Orient → Interrogate → Gate → Repair → re-Orient... — never a one-way pipeline
