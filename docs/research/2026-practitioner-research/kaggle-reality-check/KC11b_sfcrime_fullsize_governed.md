# KC11b — SF Crime Full-Size Governed Re-run (Wave-10 main): the max_delta_step fix's field validation at 878k
**Session:** `w5-sfcrime` (Colab high-mem, 8 cores / 54.8 GB) · **Repo:** origin/main `b80f016` (wave-10 live: budget cap 14400, XGB native categoricals; wave-5 `max_delta_step 0.9` multiclass default in `_boosting_params`, verified on the VM tree) · **Worktree:** `kc3-sfcrime` · nothing committed/pushed
**Protocol:** KC four-phase, registry row 10 · **This run closes P2's re-check demand: the full-size 878k governed number was [UNVERIFIED] — KC11 measured multiclass divergence pre-fix (pool shipped the class prior 2.68190) and only an EXTERNAL probe (E6, 2.43354) measured the fix. This session puts the wave-5-default FULL-SIZE GOVERNED number in the record.**

## Phase 1 — winner anchors (re-verified per LAW 0 this session)
- **Captured LB (Wayback 2015-12-14, https://www.kaggle.com/c/sf-crime/leaderboard, capture 20151214173812):** #1 `Jghjgfgh` **2.06702** [V, verbatim re-fetched this session]; capture carries **977 teams**; #2 `papadopc` 2.11607 (KC11's Papadopoulos method anchor).
- **Wayback 2016-03-10 capture (20160310183208):** 1,439 teams; #1 `mehran` **2.05079** [V, verbatim re-fetched].
- **Original comp #1 ≈ 1.95936** [V(S)] — KC11's tiering stands (final June-2016 LB not Wayback-captured; post-2018 captures are JS-rendered shells). Final team count ≈ 2,335 [V(S)] (k-chuang README).
- **KC11's "774 entries / median 2.58376" corrected:** the Dec-2015 capture parses to **978 score rows**; 2.58376 is exactly the rank-387/388 score of a 774-row truncated parse; the full-capture median is **2.60552**. KC11's rank NUMERATORS were exact all along (2.43354 → rank 148; 2.68015 → 647; 2.68190 → 656 — all reproduced this session); the denominators were the parse artifact. Honest placements: E6 2.43354 = **top 15.1%** of the 978-row Dec-2015 capture (top 18.9% of the Mar-2016 1,440-row capture); the class prior sits at the **66.2nd percentile** (646/978 better), not the 83.5th KC11 reported against the truncated parse.

## Phase 2 — Data + split (LAW 0, both hashes byte-exact)
- **Data ON THE VM** via kagglehub anonymous: `kaggle/san-francisco-crime-classification` (train+test) + `steven23/san-francisco-crime-data` (sampleSubmission). All three MD5s **byte-identical to KC11's stored verification**: train `93ff59e25c44832c29dabdbab4ea7e46` (878,049 rows), test `c533d3b2e2c3e3ff54d1530fa20744b1` (884,262), sample `65260c188ba3884bb574b19d91c7d098`. (KC11's `k-chuang/kaggle-sf-crime` slug is a GitHub repo, not a Kaggle dataset — the registry's mirror pointer corrected.)
- **Split regenerated, not copied:** `prep split --target Category --test-fraction 0.2 --seed 0` (random, the comp-convention split KC11 stored) → **ALL FOUR HASHES byte-for-byte**: manifest `50fe4fed…`, dataset `c587e7b9…`, train `f70a9b61…`, test `da9499b8…` (702,439/175,610). The KC14d pattern (regenerate-and-compare) proven a second time, now across machines (Win11 KC11 → Colab VM).

## Phase 3 — routing, screens, and the rung ladder
### 3.1 Routing verdict: TIMESERIES 0.5692 — UNCHANGED
The routing artifact KC11 priced is still live at full size on current main: the Dates column drags civic crime data into the demand-series harness (TS_GATE_02 duplicate-timestamp blocker + TS_GATE_06 irregular-grid warning), and `check` still **exits 2** on the same TS gate. The wave-10 routing fixes (public-utilities, 0-sentinel) did not touch this misroute.

### 3.2 The train-only oracle screens at full size — the wave-5/6 catch MISSES on the real data
- `check --target Category` on the ingested 878k: **safe_features (8) STILL includes Descript + Resolution** — the exact KC11 §3.3 shape, on current main, at full size.
- **The wave-5 multiclass label-map screen (`core_stat_target_leakage_multiclass_label_map`) is defeated TWICE by the real data** (measured, not asserted): (1) Descript has **879 distinct levels > the 500-level screen cap** (`_MC_ASSOC_MAX_LEVELS`); (2) the screen's exact-determinism rule (`every feature level maps to exactly one target class`) is broken by **8 of 879 Descript levels that map to 2 categories** (FALSE IMPRISONMENT → {ASSAULT, KIDNAPPING}; TAMPERING WITH A VEHICLE → {OTHER OFFENSES, VEHICLE THEFT}; 6× "VEHICLE, RECOVERED, …" → {RECOVERED VEHICLE, VEHICLE THEFT}). The fixture (5 classes, few dozen levels, perfectly clean) validated; the field (39 classes, 879 levels, 8 dirty SFPD data-entry levels) does not. The KC14d synthetic-screen lesson ("fixture-validated ≠ field-validated") repeats a third time.
- Resolution is not value-deterministic at all (all 17 levels map to 20-39 categories — post-outcome, not a value oracle) and the train-only presence channel is silent BY DESIGN on a within-train split (wave-6 Deviation 1: the channel is fed from the split's test side, which carries both columns). The real-Kaggle-shape catch (test partition lacking Descript/Resolution) needs the declared-partition channel — no studio flow supplies it today.
- **Consequence (measured below): the oracle RIDES in the governed trainer if an operator lists Descript+Resolution as features — nothing refuses them.** KC11's gap-list item 4 stays open, now with the exact defeating mechanism priced (level cap 879>500 + 8/879 dirty levels).

### 3.3 The ladder (sealed multiclass logloss, budget 3600, selection logloss, 39 classes)
| Rung | Config | Selected (inner) | Sealed | Trainer s | Note |
|---|---|---|---|---|---|
| KC11 pre-fix (stored) | RAW, boosting | naive 2.67603 (lightgbm **7.51805** DIVERGED, refused) | **2.68190** | 467 | the pool correctly refused the diverged candidate |
| **(a1) RAW exact-repro** | same config, wave-5 default live | **lightgbm SELECTED** (native 2.44172 beat one-hot 2.45634) | **2.44262** (acc 0.27038) | 1542.7 | **−0.23928 vs the pre-fix prior; zero warnings; consult 1** |
| **(a2) + classic derived (hour/dow/month)** | the E6 route, now governed | **lightgbm** (native 2.41390 beat one-hot 2.42888) | **2.41202** (acc 0.27650) | 1755.7 | **beats the E6 external probe (2.43354) by 0.0215 — the native-categorical arbitration is what E6 lacked; consult 2** |
| (a2-oracle) Descript+Resolution listed | the screen-miss probe | lightgbm inner **0.03927** (native; one-hot 1.32346) | **0.037329** (acc 0.98946) | 1314.3 | **NOTHING REFUSED — the oracle rode unchecked (consult 3); the native code columns carry the full 879-level Descript map** |
| (b) + random_forest | classic + RF, 4-family pool | — | **rc=137 (OOM KILL), no report** | 1534.5 | **the RF arm dies at t=1534.5s: the 39-class sklearn tree `value` arrays (~90-115MB/tree) blow past the 50GB VM — the KC12c "RF artifacts 130× bigger" lesson, now a hard OOM at full 39-class scale. The fit itself OOMs (~5 min in), before any artifact is written** |
| (c′) + boosting_xgb (RF-free) | classic + XGB | **lightgbm** (2.41390; **xgboost inner 2.43226, completed — honest 2nd**) | **2.412019** (identical to a2 — selection unchanged) | 2268.4 | **the wave-10 native-categorical symmetry passes its first full 39-class test: the XGB arm rode the run's arbitration verdict (native) with no per-arm matrix, no crash; the KC12c "no arm but the GBM wins" pattern repeats at 39 classes; consult 4 |
| **(d′) + ensemble_blend (RF-free)** | blend over {naive, lightgbm, xgboost} | **blend tier: weights [0.03125, 0.8125, 0.15625] over [naive, lightgbm, xgboost]** | **2.410502** (acc 0.27596; rank 119/978 = top 12.2%) | 2902.8 | **the blend harvests a small residual the single arm cannot: −0.00152 vs a2's lightgbm. The KC12c "no arm but the GBM" verdict refines at 39 classes — the homogeneous-GBM pool DOES give the XGB arm weight (15.6%); consult 5 |
| **(e) 240-round combined-best** | classic + XGB + blend @ 240r | lightgbm (inner 2.41259 at 240r); blend weights **[0, 1, 0]** — the all-lightgbm vertex, XGB archived | **2.406918** (acc 0.27942; rank 117/978 = top 12.0%, 230/1440 = top 16.0%) | 4105.6 | **THE BEST RUNG — 44.6% depth @captured anchor (37.9% @original [V(S)]); capacity buys −0.0036 vs the 120-round blend; the full-capacity refit (member plan mode=full rounds=240 cells=13.3M) stayed inside budget 3600; the blend tier collapses to the single arm at higher capacity — no residual left to harvest; consult 6 |

**(a1) detail:** the wave-7 native-categorical arbitration ran (the pool's lightgbm fit both encoder paths on the inner split and the native verdict rode to the refit); the pool selected lightgbm with inner < naive for the first time on this comp at full size; no divergence warning, no prior-ship warning, no split warnings; the sealed test scoring drew ledger consult #1.

**Cross-consistency (digit-level):** the divergence probe's one-hot+delta legs reproduce the rungs' one-hot arbitration sides EXACTLY — RAW one-hot 2.45634 (probe = a1's arbitration), classic one-hot 2.42888 (probe = a2's arbitration). Probe, arbitration and sealed scores form one mutually consistent measurement system.

### 3.4 The divergence-vs-stability anatomy (full size, the fix's field validation)
KC11's divergence ladder re-run at 878k on the trainer's own inner split (526,829/175,610 of the 702,439 train side), trainer encoder + LGBM 31 leaves / lr .05 / 120 rounds / single-thread:

| Fit | train loss r1 → r10 → r40 → r120 | inner logloss |
|---|---|---|
| RAW, no clamp | 2.70281 → 2.62630 → 3.64571 → **8.79571** (falls to r10, then EXPLODES) | **7.51805 = KC11's stored pre-fix inner, digit-for-digit** |
| RAW + max_delta_step 0.9 | 2.66921 → 2.59137 → 2.49389 → **2.43110** (monotone ↓) | 2.45634 (= a1's one-hot arbitration side) |
| classic, no clamp | 2.70810 → 2.59330 → 3.22802 → **5.13500** (rises) | 4.80750 |
| classic + max_delta_step 0.9 | 2.66810 → 2.58200 → 2.47211 → **2.39496** (monotone ↓) | 2.42888 (= a2's one-hot arbitration side) |

**The anatomy, at full size:** without the clamp the multiclass fit is not monotone-unstable from round 1 — it briefly IMPROVES below the prior band (RAW dips to 2.62630 at round 10) and then the unclamped per-class gradients explode (RAW to 8.80 by round 120; classic to 5.14). With the clamp the same fits converge monotonically to 2.43-2.39. The KC11 pre-fix measurement (inner 7.51805) reproduces EXACTLY on the same code path minus the one config line — the fix is the whole difference. New texture KC11 could not see: the early-round dip means an unclamped early-stopped fit (round ~10) would have looked BETTER than the prior on inner — the explosion is a late-round phenomenon at full size (it was already round-40 at s8 scale).

### 3.5 The oracle ride, measured end-to-end (the screen miss' price)
With Descript + Resolution listed as ordinary features the governed pipeline — screens, arbitration, refit, sealed scoring, ledger and all — produces **sealed 0.037329, accuracy 98.95%**: a 65× "improvement" over the honest 2.41202 that is pure label leakage. The native-categorical path amplifies the miss: the one-hot top-16 encoding would have limited the leak (inner 1.32346), but the native code columns carry the full 879-level Descript→Category map (inner 0.03927). The pool's honest selection machinery is working exactly as designed — it just was never told these columns are oracles.

## Phase 4 — depth vs the winner anchor (base = the real-LB class prior 2.68015 [V(S)])

| Rung | Sealed | Depth vs captured #1 (2.06702) | Dec-2015 capture | Mar-2016 capture | Depth vs original #1 (1.95936 [V(S)]) |
|---|---|---|---|---|---|
| KC11 pre-fix (prior) | 2.68190 | ≈0% (ships the anchor) | rank 656/978 | 965/1440 | ≈0% |
| (a1) RAW, fix live | 2.44262 | **38.7%** | rank 158 = top 16.2% | 286/1440 = 19.9% | 33.0% |
| E6 external probe (KC11) | 2.43354 | 40.2% (KC11's number, confirmed) | rank 148 = top 15.1% | 272/1440 = 18.9% | 34.2% |
| **(a2) classic derived, fix live** | **2.41202** | **43.7%** | **rank 123 = top 12.6%** | 238/1440 = 16.5% | **37.2%** |
| (d′) + blend | 2.410502 | 43.98% | rank 119 = top 12.2% | 232/1440 = 16.1% | 37.4% |
| **(e) 240-round combined-best** | **2.406918** | **44.56%** | **rank 117 = top 12.0%** | **230/1440 = top 16.0%** | **37.9%** |
| Captured LB #1 [V] | 2.06702 | 100% | rank 1 | 2/1440 | — |

**The governed pipeline's first full-size number beats the campaign's own external probe:** (a2) 2.41202 < E6 2.43354 by 0.0215 — the wave-7 native-categorical arbitration (native codes for the 4 string columns) is what the external probe lacked (its one-hot encoding scored 2.42888 inner, reproduced digit-for-digit by this session's divergence probe). Placements are against the two captured LBs (978 and 1,440 parsed rows); the final leaderboard's ≈2,335 teams [V(S)] would place (a2) at or better than top ~16% — KC11's "top-19%" claim is superseded by the governed number's own placement.

## Ledger discipline
All rungs share the one manifest (seed-0 random 80/20), so the holdout ledger accumulates: **a1=1 → a2=2 → oracle-probe=3 → c′=4 → d′=5 → e=6 → verify=7 consults** (train_final_scoring each; the escalation warning fired from consult 2 onward, escalating verbatim per rung — the KC14d pattern). Zero split warnings, zero label reviews, `not_resampled` throughout, adversarial validation silent at AUC 0.492 every rung (KC11 measured 0.4847 — same verdict). The first rung's test estimate (a1's 2.44262) is the ledger's "unbiased one" by the tool's own rule; the ladder's per-rung readings remain comparable because every rung re-fits from the same manifest.

## The verdict
**The wave-5 fix's field validation at full size is COMPLETE and airtight:** the same code path minus the one config line reproduces KC11's pre-fix divergence digit-for-digit (inner 7.51805); with the clamp live the identical config ships a real model — the stored full-size governed record goes 2.68190 (prior) → **2.44262 (RAW) / 2.41202 (classic) / 2.410502 (blend) / 2.406918 (240-round combined-best)** — the ladder's top beats the campaign's own external probe (E6 2.43354) by 0.0266 and reaches **44.6% of the naive→captured-winner gap, top 12.0% of the Dec-2015 captured LB (top 16.0% of Mar-2016)**. The multiclass wall is gone at every scale the record holds. P2's re-check demand is closed: the full-size 878k governed number is in the record.

**What still does not work at full size (all measured this session):**
1. **The RF arm is structurally unrunnable at 39-class full size** — OOM-killed mid-fit at t=1534.5s on a 50GB VM (the 39-class sklearn `value` arrays, ~90-115MB/tree). Wave-11 item: an RF capacity/memory guard (the KC12c artifact-bloat lesson now a hard fit-time wall).
2. **The wave-5 label-map screen misses the real KC11 oracle twice over** — 879 Descript levels > the 500-level cap, AND 8/879 levels map to 2 categories breaking exact determinism. The oracle rode to sealed 0.037329 (acc 98.95%) unchecked; the native-categorical code columns amplify the leak vs one-hot (0.039 vs 1.32 inner). Fixture-validated ≠ field-validated, third instance of the campaign lesson. Wave-11 item: raise the level cap + near-deterministic tolerance (e.g., match_share ≥ 99%) + train-only channel feed from declared-Kaggle-test schema.
3. **The TIMESERIES misroute and its EXIT-2 gate persist** at full size on current main (0.5692 confidence, the same TS_GATE_02 duplicate-timestamp blocker) — the routing artifact KC11 priced is still the first thing an operator hits.
4. The blend tier at 39 classes is a small honest residual-harvester (+0.0015 over the best single arm) — it does NOT need RF to work, but it inherits the member-plan budget wall KC12c measured if run with a binding budget at this scale (members refit sequentially at 120/31 with time to spare here at budget 3600).

## The verify-run replay (the house contract)
`train --verify-run` on the best rung (e_cap): **`{"status": "verified", "manifest_hash": "50fe4fed…"}` — rc=0 in 2221.3s.** The 240-round lightgbm refit + sealed scoring replayed byte-identically against the recorded artifact (the wave-10 replay fingerprint machinery clean on the multiclass path). The holdout ledger closes at **7 consultations on manifest 50fe4fed: 6 × train_final_scoring + 1 × verify_replay** (sqlite-confirmed).

## Session-ops record (the KC14d/KC12c operating pattern, third outing)
- Data ON THE VM (kagglehub anonymous), all MD5s verified against KC11's stored anchors before any rung.
- Long ladders DETACHED (nohup) + local watcher on the state JSONL — the pattern carried the whole session through: 2 kernel-transport abandonments (websocket → ssh), ~10 DNS-flap windows (one total WSL-network outage, recovered in <2 min), 4 stale-SSH 429 cycles, and a launcher double-fire (disclosed, Deviation 4).
- Slim-every-rung discipline: full reports 243-407MB each on the VM; slims 80KB-246KB downloaded immediately (the 162MB blend-member leak found and re-slimmed mid-session; the RF rung died BEFORE its bloat could ever be written).
- VM: 8 cores / 54.8GB; trainer single-threaded per candidate; full ladder wall ~4.6h of VM compute across 8 rungs + probes.

## Deviations & honest notes
1. The first divergence-probe attempt crashed on the wave-10 budget cap (probe asked budget_seconds=100000 > 14400; pydantic refused). Re-run with 14400. Disclosed.
2. KC11's LB denominators corrected (above) — rank numerators confirmed exact.
3. **Rung (b)'s config as tasked (+RF on the cumulative pool) cannot complete at full 39-class scale:** measured rc=137 (kernel OOM kill) at t=1534.5s. The 4-family pool as tasked is structurally unrunnable on a 50GB high-mem VM — the 39-class sklearn tree value arrays (~90-115MB per tree × 300 trees) exceed RAM during the FIT. The (c)/(d) rungs therefore run RF-free (c_xgb_norf/d_blend_norf), disclosed as the (c′)/(d′) rows; the tasking's "combined-best" (e) inherits the constraint.
4. **A launcher double-fire incident (disclosed):** my resilient-retry SSH wrapper re-fired the batch-3 launch after a broken pipe, starting a duplicate ladder (pid 35699) ~19 min after the first (pid 31126). The duplicate ran its own b_rf prework for ~6 min before being killed; no artifacts were corrupted (b_rf.json is written only at run end; the surviving process wrote it — or in this case died by OOM — independently of the duplicate). Lesson recorded: never put launch commands behind a retry wrapper; retries are for idempotent reads only.
5. The c_xgb rung as first queued (cumulative, with RF) was killed pre-emptively at ~8 min — its RF arm would have repeated (b)'s OOM death AFTER computing the XGB evidence but BEFORE writing any report (the report is end-of-run), losing the evidence. The RF-free c_xgb_norf replaces it.
6. The websocket exec transport was abandoned mid-session (repeated connection-lost/DNS flaps); all operations moved to `colab ssh` with `--force` reconnects. The kernel was restarted once early (a stuck `find` blocking the exec queue); detached nohup processes were unaffected (the documented pattern).
7. Nothing committed/pushed; artifacts on the VM + slims downloaded locally (worktree `data/kc11b_colab_evidence/`).

## Registry corrections (row 10)
- Access: kagglehub `kaggle/san-francisco-crime-classification` + `steven23/san-francisco-crime-data` (anonymous; KC11's `k-chuang/kaggle-sf-crime` is a GitHub repo, not a Kaggle dataset — pointer corrected).
- Captured-LB stats: 978 score rows in the Dec-2015 capture (median 2.60552), not 774/2.58376 (KC11's truncated parse); rank numerators confirmed exact; E6's honest placement is top 15.1% of that capture, not top 19%.
- The full-size governed record is now [V]: **2.44262 (RAW) / 2.41202 (classic) / 2.410502 (blend) / 2.406918 (240r, verify-replayed)** — the multiclass wall item is CLOSED at 878k; the wave-5 fix is field-validated end-to-end.

## Caught / missed / gap list
**Caught (re-measured at full size this session):**
- The class-imbalance screen on the 39-class target (fired in `check`, same as KC11).
- The pool's logloss selection integrity: pre-fix it REFUSED the diverged candidate (reproduced at 7.51805); post-fix it SELECTS the stable one; a leak-riding candidate would be selected too (the pool cannot know) — selection machinery working as designed at every rung.
- Adversarial validation silent (AUC 0.492) — no train/test distribution shift on the random split; identifier screens silent (no false blocks); the 2,323 exact duplicates stayed below threshold (0.26%) as in KC11.
- The budget/refit planner: full capacity kept at 120/31 AND at 240/31 (member plan `mode=full rounds=240 cells=13,346,341` inside budget 3600) — no silent capacity downgrade anywhere on the ladder.
- Ledger discipline: consults 1→6 (+1 verify) with escalating warnings, all disclosed per rung.
- KC11's s8-scale numbers re-anchored: RAW s8 lightgbm inner 13.71662 / v2 7.93775 (stored) — the full-size anatomy brackets them (inner 7.51805 RAW / 4.80750 classic unclamped).

**Missed (all measured this session, all new vs KC11's list):**
1. **RF arm OOM at 39-class full size** (rc=137, t=1534.5s) — the 4-family pool as tasked is structurally unrunnable; no pre-fit memory guard exists.
2. **The wave-5 label-map screen's double field-miss** (879 levels > 500 cap; 8/879 multi-category levels break exact determinism) — the oracle rode to 0.037329 sealed.
3. **The blend member artifact bloat** — the blend rung's report carries FULL member models (407MB full report; the XGB member's save_raw JSON alone is 138MB, 5.7× the lightgbm text). The KC12c 130× lesson extends to XGB native JSON at multiclass scale.
4. KC11's persistent items remain: the TIMESERIES misroute + EXIT-2 gate; no multiclass calibration guard (the oracle run sealed 0.037 with zero calibration warnings); the `lag(X)`-style unguarded proposals were not re-tested this session.

**Gap list (ranked, priced):**
1. **Descript/Resolution catch at full size** — raise `_MC_ASSOC_MAX_LEVELS` above 879 (or scale it), replace exact determinism with a tolerance (match_share ≥ ~99%), and feed the train-only channel from a declared external-test schema; measured price of the miss: sealed 0.037 vs honest 2.41 — the single largest governance gap in the comp record.
2. **RF memory guard** — a pre-fit estimate of tree memory (rows × classes × leaves) with a graceful `unavailable_random_forest (memory)` status instead of a kernel OOM kill.
3. **Routing: a civic/multiclass escape from the Dates-column timeseries gravity** — the same EXIT-2 gate KC11 hit is still the operator's first obstacle.
4. **Blend member model slimming in-artifact** — the blend tier should record member plans/weights without embedding full boosters (verify-run replay can refit from the plan).
5. Multiclass calibration guard (KC11 item, still open — now measurable with the stable fit: e_cap brier_macro 0.021761 as the healthy reference band).
