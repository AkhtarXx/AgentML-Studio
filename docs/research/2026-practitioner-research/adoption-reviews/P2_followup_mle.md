# P2-r2 — Product MLE Re-Evaluation after Fix Waves 3–6
**Persona:** Senior MLE, B2B SaaS (churn-propensity + ranking, 2M events/day)
**Prior verdict (P2):** PILOT, hygiene layer only; flip = "wire the serving path"
**New verdict: PILOT — scope WIDENED (governed trainer now in scope for baselines/pre-prod), not flipped.** "The flagship argument got stronger, not weaker."

## What changed vs what didn't — the git diff tells the story
"43 files, +9,847/−151 — all in trainer, screens, actions, docs, tests. **Zero bytes touched in monitor.py, ml_test_score.py, datalake.py, warehouse.py, mcp_server.py, holdout_ledger.py, explain.py, cli.py.** The serving path is not wired."

## Key upgrades verified
1. **Multiclass path: TRUE, verified** — Otto full protocol exit 0, sealed 0.50627, **parity with external GBM at Δ1.4e-4**; per-class Brier; replay byte-identical. Host NN beaten.
2. **Adversarial validation: TRUE — and it matters more than the brief says.** "My P2 'DAILY' was partly praise for a screen that wasn't running on my data" — the >100-distinct fix revived it on churn-extract shapes.
3. **Intake refusals: the new killer feature.** "A declared leak *cannot reach the matrix* by default" — the sum-identity, train-only, and multiclass label-map screens are wired to both trainer refusal and check exit-2.
4. **Trainer upgraded to TRY for governed baselines** — "the intake refusals make it the only trainer I've used where a declared leak cannot reach the matrix by default."

## Honest corrections
- Native categorical "+0.044" was a **fixture number**; the real Amazon mirror measured +0.016 (KC5, disclosed in the same doc)
- "max_delta_step top-19% on SF Crime" is an **external-probe number**; the full-size 878k governed re-run is [UNVERIFIED at full scale]
- Budget accounting is **honesty, not enforcement** — default is still 10s, pre-work still unbudgeted

## New risks P2 is pricing in
1. **Routing artifacts can hard-block CI** (KC11: crime→timeseries exit-2; KC9: raw-UCI→healthcare)
2. Full-size governed SF Crime post-fix not in the record
3. Calibration slope still unflagged (KC5 gap #6, open)

## Flip condition — unchanged and sharpened
"Wire the serving path. Every primitive still already exists (compare_versions, predict_with_report, monitor_model, the auto-drift receipt engine); it is still the last mile to my actual serving traffic, still the one Breck slot the platform correctly refuses to claim, and after six waves of excellent pre-prod work it is now the *only* thing between this tool and my team's production week."

## Why not PASS
"A vendor that publishes its own 7-of-28 score, its own fixture-vs-real gap (~0.07), and its own diverging-candidate ladder is a vendor I can run in CI without holding my breath. 1711 tests collected, 0 failing — I verified the count myself."
