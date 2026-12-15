# KC15b — Rossmann Full-Stack Re-run (Wave-4 #4): Entity Delivers 0.15578; Rolling Inner-Proven, Tier-Sealed
**Worktree:** `kc5-blind-b` @ `cc4370f` · **Split:** KC15 byte-identical (970,379/46,830, cutoff 2015-06-20; v5 indices verified) · **Patch check:** KC15's dirty harness diff byte-identical to promoted `5979b78` before reset · **Ledger:** 9 consults, all disclosed

## The ladder (sealed RMSPE, competition convention)

| Rung | Inner lgbm | Sealed | Note |
|---|---|---|---|
| KC15 sealed | 0.19604 | 0.20614 | pre-wave-7/8 |
| (a) baseline repro | 0.19673 | 0.20938 | fix-6 drift attributed |
| **(c) + entity Store** | 0.16339 | **0.15578** | **KC15's ≈0.151 per-store-calibration rung REPRODUCED — 47.5% of the winner gap by one fix** |
| (b) + rolling (6 cols) | 0.15483 | 0.23818 (partition-causal 0.23136) | **40/15 cell_tier** — capacity-starved |
| (bc) rolling+entity | **0.15255** | 0.23818 (= bc) | **best inner of the ladder (−22.5% vs baseline)** |
| (d) + TS classics | 0.15255 | = bc | **classics lost 22× once rolling exists** — the wave-8 fixture verdict inverts on real data |
| (e1) rmspe selection | 0.15255 | = bc | ordering robust — no-op |
| (e2) + alignment | 0.15255 | 0.24376 | **HARM +0.0056** — transform-coupling gap (below) |
| (f) capacity 400/63 | 0.15668 (WORSE inner) | 0.76659* | *refit timeout → constant; rolling already carries what capacity buys |

## The three findings that price wave-11

1. **The rolling family is inner-proven but tier-sealed:** inner 0.15255 (−22.5%) proves the winners' #1 family's value, but the 47.5M-cell rolling matrices fell to the 40/15 cell tier on EVERY attempt (fix-8's time-aware estimate is load-sensitive; fits stayed byte-identical, only the refit decision moved — recorded + replayed). Sealed rolling numbers are capacity-starved, not family-starved. **The merged budget cap 14400 (`7e52449`) is the unlock — next session re-runs rolling at full capacity.**
2. **Transform-coupled alignment HURT:** the shipped metric_alignment fits in the model's target space (log1p here — factor 0.99877) where KC15's raw-space shrink measured −0.0116; sealed +0.0056 harm. Fix: transform-aware alignment (fit in the metric's natural space via the recorded inverse transform). Wave-11 item.
3. **Trainer `rolling_stat` bans the target as value** (by design, test-asserted) — the winners' rolling-of-TARGET aggregates are only reachable via the prep action (vocabulary asymmetry, disclosed); a causal target-aggregate escape for the trainer is the wave-11 item.
4. **Partition-causal optimism measured** (pre-registered probe): rolling windows read earlier test rows' targets — +0.0063-0.0066 sealed optimism on every rolling rung. The manifest-cutoff awareness fix stands priced.
5. **Cross-wave replay break confirmed:** KC15's pre-wave-8 report no longer verify-runs under main (fix-6 stamps [28]→[19,21,23,35]) — the wave-10 fingerprint messaging (merged) now explains it cleanly.
6. **Capacity inverted:** 400/63 scored WORSE inner than 120/31 once rolling features exist — the features carry what capacity was buying (KC15's gap ladder re-prices itself as features land).

## Field validations banked
- **5979b78 harness fix:** the exact pre-patch crash site passes the full 10-gate harness in 95.0s (TS_GATE_08 ✓, no IndexError)
- **Fix-8 boundary:** time_headroom rescued the 35.9M-cell rungs (a/c at 120/31) — the estimate's load-sensitivity is the honest boundary
- LightGBM native won every rung by arbitration (0.163 vs 0.283 inner)

**Bottom line:** Rossmann 0.20614 → **0.15578 sealed** (82% depth, winner 0.10021) with a measured, priced path to the 0.118-0.13 band: rolling at full capacity (14400 budget, merged) + transform-aware alignment + target-aggregate rolling in the trainer.
