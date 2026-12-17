# KC14f — Santander CTP with the Wave-12 FE Vocabulary: 84.57% → 90.67% (the blend tier's first positive verdict)
**Session:** `w5b-ctp-fe` (Colab high-mem) · **Tree:** `5702bef` · **Data:** MD5s EXACT on VM (train `0c3586fb…`, test `04a6fbaf…`) · **Split:** KC14d parity byte-matched (`0829e3b4…`, 160k/40k) · **Anti-cheat:** every number tool-produced, replay-recorded, ledger-metered (2+3+1 consults + 1 verify)

## The ladder (selection auc, budget 3600)

| Rung | Selected | Sealed AUC | Depth vs 0.92573 [V] |
|---|---|---|---|
| (a) baseline | linear (.85678) | **0.8600562281883745** | 84.57% — KC14d EXACT to the last digit |
| (b) +frequency_encode | lightgbm (.85122; linear **collapsed .50527**) | 0.857860 | 84.06% |
| (c) +target_encode (prep-action OOF, folds=5) | lightgbm (.85704) | 0.862176 | 85.07% |
| **(d) + ensemble_blend over (c)** | lightgbm + blend **[0.391, 0.516, 0.094]** | **0.886025** | **90.67%** |
| (e) freq+te combined | lightgbm | 0.862003 | 85.03% |

**(d) replay-verified byte-identically** (verify 1051s, code 0).

## The four answers (measured, no forcing)

1. **Does frequency flip linear→gbm? YES — but by BREAKING the linear, not helping the gbm.** The count views collapsed the linear arm's inner AUC 0.85678→0.50527 (unscaled heavy-tailed counts wreck the logistic fit); lightgbm moved laterally (0.85082→0.85122); the flip sealed −0.0022 BELOW the linear baseline. **KC14's external +0.0124 (OOF-protocol) did NOT survive the sealed split + inner selection — the honest negative.** Priced follow-up: arm-scoped `scale_features="standardize"` was built exactly for this freq×linear interaction (untested in this ladder).
2. **TE delivered +0.0021 sealed (0.86218)** — modest, consistent with per-column te alone-AUROC ≈0.517, and **counterfactual-verified as signal, not sealed-label echo** (strict train-only maps 0.86277 vs transductive 0.86218 — NO inflation; 11.3% of predictions changed). The trainer's TE ARM could not engage (te_arm = target_encode AND any_categorical; the var_* are numeric — a product gap priced: the trainer's TE surface is categorical-only, only the prep action reached numeric columns).
3. **The blend tier's FIRST positive campaign verdict: +0.0260** — a completed simplex search (search_truncated FALSE, unlike KC14d's truncated one) over (naive-prior, linear, lightgbm) = 52% linear + 9% lightgbm tilt + prior shrinkage, the classic CTP linear-gbm decorrelation. **KC12c's Criteo negative does not generalize** — on CTP the blend is worth +6.1pp depth. Cost side (the KC4 divergence re-measured): ECE 0.228 vs the best single's 0.0433 — AUC-selection ships the blend while (c) remains best-calibrated.
4. **Leak screens on encoded columns: green, twice over** — strongest var_*_te alone-AUROC 0.5173 (nowhere near the 0.85 band); detect_in_loop_target_encodings: 0 offenders. **Measured screen blindness disclosed:** the 9.4k-96.6k-level columns sit far beyond the screen's 500-level cap (the fixture was 30 levels — the real comp's columns are invisible to the source walk; correct-OOF behavior carried the day).

## The wall of the run — the drift receipt at full size (4th datapoint)
The target_encode action committed v2 (644MB, 402 cols) in ~39 min — then **the save-receipt auto-drift ground >3h single-core** (py-spy: 98.3% CPU; the docstring's own cost: "each version's CSV is re-parsed once per column" — 202 matched columns × 2 versions ≈ 400 file passes). v2 was already committed (the lake commits before the receipt); recovery per the KC17 pattern (data-verified synthetic success record, byte-exact te math verified). **The HALF-FLIP fix item (per-apply harness cache + fused column scans) now has 4 datapoints: KC14d >62min @307k, Allstate >2h @188k, CTP >3h @200k×402, KC17's 4 OOMs.**

## Scoreboard
**Santander CTP: 0.86006 → 0.88602 sealed AUC (84.57% → 90.67% depth)** — the wave-12 vocabulary's first full-size win, delivered by TE (+0.0021) and above all the blend tier (+0.0260), NOT by the counts (honest negative; the linear-arm collapse is the mechanism to study, with arm-scoped scaling + the trainer's categorical-only TE gap as the two priced follow-ups). Still below the external anchors (+counts 0.913, no-trick 0.900).
