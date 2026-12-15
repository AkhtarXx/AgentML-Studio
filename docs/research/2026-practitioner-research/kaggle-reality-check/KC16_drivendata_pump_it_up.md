# KC16 — Pump it Up (DrivenData #7): The First Non-Kaggle Competition — 93.7% Depth
**Platform:** DrivenData (first non-Kaggle tier entry, per the product owner's directive) · **Run:** Colab standard session (12GB/2vCPU, ~18 min wall) · **Code:** main @ `0b9e913` · **Provenance:** DrivenData's own winners repo (`raw.githubusercontent.com/drivendataorg/pump-it-up/master/data/`), 4 files MD5-verified on the VM, byte-exact vs HTTP HEAD; naive anchor 0.5431 reproduced EXACT (functional share 0.54308)

## The ladder (accuracy of record; holdout ledger-metered, 5 disclosed consults, first estimate = unbiased)

| Rung | Selected | Sealed acc | Sealed logloss |
|---|---|---|---|
| Naive constant | — | 0.54125 | — |
| (a) base | lightgbm (native cats) | 0.79840 | 0.49671 |
| (b) RF | **random_forest** | 0.80564 | 0.48365 |
| (b) XGB | lightgbm (XGB lost inner 0.585) | 0.79840 | 0.49671 |
| (b) blend | lightgbm+blend | 0.79857 | 0.49773 |
| **(c) combined** | **blend: RF 0.594 / lgbm 0.406 / xgb 0.0 / naive 0.0** | **0.80875** | **0.47462** |

**Depth: (0.80875−0.5431)/(0.8265−0.5431) = 93.7%** vs the official 2017-01 winner snapshot (madRid 0.8265, host-repo [V]); 91.8% vs the Oct-2026 rolling top 0.8325. Replay: `--verify-run` → **verified** (the RF-dominant blend replays byte-identically).

## What transferred unchanged (wave-7/8 on a third platform's data)
- **Categorical arbitration fired and native WON** (inner 0.51522 vs one-hot 0.53921) on the string-heavy shape (ward 2,092 levels, subvillage ~19k) — the 2026 #1 writeup's headline call ("native categorical encoding did most of the climb"), made blind by the tool's own inner-split arbitration
- **The RF arm is this comp's winner-family** — beat lightgbm on inner, took 59% of the blend weight; matches zlatankr's 0.8181 single-RF signature [V]
- **Blend tier +0.0032 over the best single** — Porto's "2 single models would have been enough" reproduces on comp #3
- **XGB honest loss** (the Criteo pattern repeats on multiclass)

## New measured findings (backlog re-priced)
1. **Routing MISROUTE:** water-infrastructure data → ecommerce/merchandising (conf 0.36) — the KC1 routing-family issue, now on non-Kaggle data; a public-utilities/infrastructure domain branch is the fix
2. **The 0-sentinel repair gap:** the sentinel screen correctly flags construction_year/gps_height/population (the winners' documented median-repair move: matthew_brown_iowa [V]) but `prep suggest` proposes nothing — the KC14b dominant-value lint backlog, re-priced on comp #3
3. Residual −0.0177 decomposition: geographic kNN features (22.2% of the 2026 winner's importance — a grouped-stat capability slot), ensemble breadth (bagging tier unrun), zero-FE baseline note (all rungs raw features, LAW 2)

## Disclosures
Rolling practice comp (anchored via the host's 2017-01 snapshot + current rolling top, both cited); LAW 1 handled by directive-fixed ladder (no winner-method config); ADC expiry at ~70 min retried clean; ensemble_bagging rung noted as next (winner-side 11-seed bag [V]).

**Registry deliverable:** `REGISTRY_NON_KAGGLE.md` (commit `5223c75`) — 7 [V]-anchored candidates (DrivenData 50+ open winner-code comps [V], OpenML published-SOTA, Numerai honestly not-ended-shaped, Zindi credential-gated).
