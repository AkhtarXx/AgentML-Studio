# KC12c — Criteo Ensemble Rungs (Wave-5): The Blend Tier's Honest Verdict
**Tree:** `0b9e913` (KC12b v4 exact — drift-check passed to 6 decimals) · **Data:** MD5s EXACT vs winners' README · **Splits:** v3/v4 seed-0 manifests · **Budget:** 3600 (the pre-merge cap) · **Ledger:** 5 consults, all flagged

## The ladder

| Rung | logloss | AUC | Depth | Verdict |
|---|---|---|---|---|
| (a) 2M baseline | **0.464185** | 0.78003 | **84.35%** | v4 repro EXACT (est 1386s vs 1393s — jitter) |
| (d) 1M blend, 4-family pool | 0.467242 | 0.78004 | 81.9% | weights [0,0,1,0,0] — search TRUNCATED; RF member archived |
| (e) 1M blend, RF priced out (added diagnostic) | 0.467242 | 0.78004 | 81.9% | weights [0,0,1,0] — **search COMPLETED, no move** |
| (c) 2M bagging=4 | 0.494492 | 0.75910 | 60.08% | 1×full 120/31 + 3×tier 20/15 — **REGRESSION** |
| (b) 2M blend, base pool | 0.510882 | 0.73368 | 46.96% | lgbm member fell to 20/15 — **REGRESSION** |

## KC13b's question — ANSWERED
**No arm but the GBM ever gets weight, including under fully-completed searches** ((e) proves the truncation hid nothing). The diversity exists in inner-OOF (lgbm 0.46681 / RF 0.48572 / XGB 0.49037 / linear 0.53333) but convex mixing does not improve logloss along the searched simplex. **The Criteo residual is not harvestable by the blend tier as built — it lives where KC13b pointed: FFM interactions + feature vocabulary + full 45.8M scale.**

## The budget wall, measured three ways (all pre-merge cap `le=3600`)
1. (d): the 4-family pool at 1M ate the entire budget (5026s wall) — in-flight fits overshoot the deadline; RF archived; search truncated.
2. (c): a true 4×full seed bag needs ~5500s (54% over the cap); the shipped 1+3 downgrade averaged weak members with the strong → −0.030 logloss.
3. (b): **member refits serialize with NO JOINT BUDGET PLAN** — the linear member's refit ate the headroom and the SELECTED lightgbm member fell to 20/15 → −0.047 logloss. **Under a binding budget the blend tier doesn't just fail — it destroys the selected member's capacity.** → Wave-11: a joint member-refit budget plan + the merged 14400 cap re-test.

## New product findings
- **RF member artifacts are ~130× bigger** (4.76GB run JSON vs 20-38MB — the serialized 300-tree model) — artifact-slim contract item (wave-10/11).
- **Session died at its ~11h lifetime limit mid-download** — the slim-extract raced and lost; all analytical fields preserved via summaries/state/events (the extract-early law upgraded: slim heavy artifacts IMMEDIATELY, don't wait for session end).
- Orphan-kernel recovery matured: a read-only second kernel polls the state JSONL — never blind-retry a script whose events already streamed.
- ADC needs explicit `GOOGLE_APPLICATION_CREDENTIALS` in WSL; websocket lifetime ~10 min all day.

**Scoreboard: Criteo stays 84.3% (honest — the ensembling tiers moved nothing up; two budget-constrained variants actively regressed). Path to 0.4446: FFM-class interactions + vocabulary + 45.8M scale, with budget 14400 + joint member planning as the enabling items.**
