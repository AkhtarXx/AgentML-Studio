# KC14c — Allstate Full-Stack Re-run (Wave-4 #3): Blend Diversification + Two New Measured Walls
**Worktree:** `kc4-mirrors` @ `cc4370f` · **Split:** KC14's stored manifest byte-identical (150,654/37,664; the earlier "37,644" was a typo vs the artifact) · **Ledger:** 8 train consults + 1 verify (KC14's 2 + these 6 rungs), all flagged

## The ladder (MAE; anchors: naive 1809.20 · winner Bishwarup 1109.71 · KC14 log-trick probe 1149.20)

| Rung | Inner winner | Sealed | Depth | Δ vs KC14 1185.68 |
|---|---|---|---|---|
| (a) baseline repro | lightgbm **native** 1191.83 | **1182.84** | 89.54% | −2.84 |
| (b) + XGB | lightgbm 1191.83 (xgb 1205.18 lost) | 1182.84 | 89.54% | −2.84 |
| (c) + RF | lightgbm (**rf `timed_out`**) | 1184.94* | 89.24% | −0.73 |
| (d) + ensemble_blend | blend inner 1188.65 | **1180.12** | 89.93% | −5.56 |
| **(e) + metric_alignment** | blend aligned | **1179.75** | **89.99%** | **−5.93** |
| (f) capacity probe 400/63 | lightgbm one-hot **1159.71** | 1441.65* | 52.55% | +255.97 |

`*` degraded-refit paths (below). **(e) replay-verified byte-identical.** Parity proof: the one-hot arm reproduced KC14's stored inner 1192.2892439389316 EXACTLY, then wave-8 code-maps + arbitration sent the refit native (−2.84 for free).

## The blend weights — KC13b's question, answered on real data
**[naive 0, linear 0, linear_cv 0.109, lightgbm 0.672, xgboost 0.219]** — **XGB, the winner's own family, earns 21.9% despite losing single-model selection**, and linear_cv 10.9% (the Allstate 2nd-place "tuned linear matched XGB" echo). Ensembling prices at −2.72 MAE through the tool; the single-candidate pool couldn't express this diversification.

## Two NEW measured walls (wave-11 backlog)

1. **The RF budget wall generalizes:** at the disclosed constants (300 trees, `max_features=1.0`, n_jobs=1, 112,990×687 one-hot) the inner fit costs **~10,900s measured — 3.0× the hard 3600s `budget_seconds` cap**. RF reports `timed_out` honestly and drops from the blend; the cascade (negative remaining budget → cell_tier → inner_fit_fallback) disclosed. Backlog: budget-aware RF constants (feature subsampling / tree cap under the deadline).
2. **The capacity-probe paradox (the headline):** 400/63 improved INNER by −32 (1159.71; the arbitration FLIPPED to one-hot at capacity) — but the 103.5M-cell one-hot refit tripped the 80M deep tier → member downgraded 20/15 → XGB archived → blend truncated → sealed **1441.65**. **The best inner models of the ladder shipped the worst sealed score — the winner's public-script capacity edge is exactly what the 3600s cap + cell tiers cannot deliver at this scale.** Backlog: a capacity-aware refit tier that treats the CONFIGURED rounds/leaves as the shippable contract.
3. **Metric_alignment refuted the plan's assumption:** median-shift −23.689 gave only −0.37 sealed — the log-trick (KC14's −36) is a **fit-path transform (L2 on log1p → expm1), not a post-fit location correction**. The trainer still lacks a target-transform op (KC14 finding #4 stands, now measured twice).

## Fix-8 field validation (the wave-7 Porto regression fix)
All primary rungs record `decision=time_headroom` (estimates 474–693s fitting the remaining budget, **keeping 120/31** — KC14's actual params, apples-to-apples). (c) records the honest `cell_tier`→`inner_fit_fallback` cascade; (f) records `cell_tier` at 20/15. Every decision in the artifact, replayed verbatim.

## Other disclosures
xgboost 3.2.0 (env-level stamp only — the artifact dependency stamp doesn't pin the xgb version; gap noted); budget 1800→3600 (wave-8 fit costs; refit params unchanged); rung (d) ran without RF (the measured timeout would have archived every member and priced "blend of archived models"); a budget=14400 config attempt **bounced off `le=3600`** — the W10-A budget-cap fix (3600→14400) is confirmed needed by two comps in one day.
