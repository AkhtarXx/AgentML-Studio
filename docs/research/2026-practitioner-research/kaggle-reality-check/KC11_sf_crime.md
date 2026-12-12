# KC11 — SF Crime Classification (2014-15): the 878k multiclass rung
**Worktree:** `kc3-sfcrime` · all commands `python -m studio.cli` · all numbers measured this session (Win11, i5-135U, 15.4 GB RAM, no sibling contention) · nothing committed (git clean).
**Session:** ses_d96001b87ffesYyB6fiz2gsS94 · **Date:** 2026-12-13 · Protocol: KC four-phase, registry row 10.

**VERDICT (scale): CLEAN PASS — 878k ingests in 99.1s/1,613 MB; full multiclass trainer 508.4s/2,223 MB with 87% budget headroom. KC7's envelope holds.**

**VERDICT (multiclass): "The wall moved, but the tool still cannot climb it." The path runs (39 classes, logloss selection, per-class Brier, no binary collapse, the pool CORRECTLY refuses its broken candidate) — but the LightGBM candidate diverges so hard (train loss RISES 2.73→13.34) that the governed pipeline ships the class prior: sealed 2.68190 — the constant 83.5% of the leaderboard beat. ONE config line the tool does not expose (`max_delta_step 0.9` — the top-ranker kernel's own value) converts it to 2.43354 = 40.2% depth, top-19% of the captured LB. "The multiclass wall of KC5 is no longer a wall; it is a floor — and the floor is exactly one max_delta_step away from knee-deep water."**

## Phase 1 — Winner anchors (honestly tiered)
No public 1st-place solution [V]. Captured LB (Wayback Dec 2015): #1 2.06702 (knowledge-comp public); 774 entries: median 2.58376. Original comp #1 ≈1.95936 [V(S)]. **Class-prior on the real LB = 2.68015 [V(S)] — my full-size sealed measurement 2.68190 cross-validates to 0.07%.** Documented methods: top-ranker kernel (LGBM multiclass, lr 0.4, 41 leaves, max_bin 465, **max_delta_step 0.9**, hour the top feature) [V]; Papadopoulos NN + per-address log-odds (inner 2.19) [V]; Abouelnaga arXiv RF 2.39031 = top 18% [V].

## Phase 2 — Data (mirror verified, zero-cred)
`k-chuang/kaggle-sf-crime` all.zip. train 878,049×9 / test 884,262×8 verified exact on every documented anchor (39 categories, districts row-for-row == Abouelnaga; 2,323 exact dups; 67 mispelled coordinates; Kaggle test = alternate-weeks design). Ablation subset: stride-8 = 109,757 rows (spans all eras — head-cut would be one-era bias); headline runs FULL-SIZE.

## Phase 3 — The run
**3.2 Routing: TIMESERIES (0.5692)** — the Dates column drags crime data into the demand-series harness, which audits `Y` (LATITUDE) as the "primary endogenous target series"! Harness sample sees 38/39 classes (TREA's 6 rows invisible).
**3.3 `check` → EXIT 2 on a timeseries gate** — TS_GATE_02 duplicate-timestamps (878k incidents share minutes — expected for crime, fatal for a demand series). **"Safe features (8)" includes Descript + Resolution — the two TRAIN-ONLY label oracles** (Descript is a deterministic function of Category; Resolution is post-outcome). Root cause: `_binary_target_levels` returns None for k>2 → the AUROC family silently skips. **KC6 fixed BINARY string labels; multiclass string labels still bypass — the campaign's 4th string-label instance.** Correct: class-imbalance fired on the 39-class target (the one multiclass-aware screen).
**3.4 `prep suggest`: datetime_parts(Dates) proposed BY NAME (the classic SF Crime features) — and prep-apply WORKS end-to-end (v2, findings diff).**
**3.5 THE MULTICLASS TEST:**
| Run | Outcome |
|---|---|
| RAW (random split) | lightgbm inner **13.71662** (train loss 13.34 — DIVERGES) → pool selects **naive → sealed 2.67929** |
| Divergence ladder | 1r: 2.7374 → 40r: 3.7477 → 120r: 13.72; **+max_delta_step 0.9: 2.4840**; sklearn multinomial logistic on the same matrix: 2.57542 — the matrix is fine; the FIT is the pathology |
| **config.derived + multiclass** | **HARD CRASH** (IndexError trainer.py:1542→587: binary GD logistic on 39-class labels) |
| **discover + temporal manifest** | Dates excluded (split key) → **TREA unseen-label hard gate (KC5's OLD gate!)** — 6-row classes cannot survive temporal splits |
| v2 (datetime_parts as prep columns) | **Completes** (lightgbm inner 7.94, still > naive → prior ships) — the ONE working route for the classic features |
| **FULL-SIZE 878k** | **508.4s / 2,223 MB / 13% of budget — sealed 2.68190; replay byte-identical** |

**3.7 External probes:**
| Probe | Sealed logloss |
|---|---|
| E4 classic + multinomial logistic | 2.59283 (≈ LB median) |
| E5b top-ranker kernel replica | 2.65524 (overfits at subset scale — its lr-0.4 tuning wants 878k) |
| **E6 classic + trainer LGBM + max_delta_step 0.9, full-size** | **2.43354** (acc 0.269) — rank 148/774 = **top 19%** |
| Papadopoulos log-odds + fixed capacity | 2.48871 (a WASH — the winners' FE lived inside NN/ensemble stacks at full scale: capacity, not raw FE) |

## Phase 4 — Deep waters
| Model | logloss | Captured-LB placement |
|---|---|---|
| Class prior (real LB) | 2.68015 | rank 647 (83.5% beat it) |
| **Governed tool (ships the prior)** | **2.68190** | rank 656 (84.8 pct) |
| E4 logistic | 2.59283 | rank 431 (≈ median) |
| E3 classic+delta (subset) | 2.48366 | rank 189 (24.4 pct) |
| **E6 full-size + delta** | **2.43354** | **rank 148 (19.1 pct)** |
| Abouelnaga RF (top 18%) | 2.39031 | — |
| Captured LB #1 [V] | 2.06702 | — |

**Governed depth ≈ 0% (it ships the anchor); E6 = 40.2%** of naive→verified-top (34.2% vs the original [V(S)] 1.95936). Anchor caveat: no winner writeup; the 2.06702 is the knowledge-comp public LB; placements indicative, not their-leaderboard scores.

## Caught / missed / gap list
**Caught:** class-imbalance on the 39-class target; **the pool's logloss selection REFUSING the diverging candidate (no silent binary collapse — KC5's headline fear, disproven)**; zero identifier false-blocks; adversarial silent 0.4847 (correct); ledger + byte-identical replay; budget/prework surfaced; datetime_parts proposed AND applied through the governed executor; the scale rung inside the envelope.
**Missed (all pinned, all measured):** (1) **Descript + Resolution blessed as SAFE** (train-only label oracles — 4th string-label instance, now with class-count as the one-character difference); (2) **check EXIT 2 on a timeseries gate** (routing artifact hard-blocks the actual task; latitude as "target series"); (3) **the multiclass LightGBM diverges with NO warning and NO config reach** (train loss rises; the fix is one parameter); (4) **config.derived + multiclass = hard crash**; (5) **discover + multiclass = triple-blocked** (split-key exclusion → TREA unseen-label gate → scorer crash); (6) `lag(X)` — a nonsense lag of longitude proposed unguarded; (7) 2,323 dups silent (0.26% below threshold); (8) no multiclass calibration guard (13.72-vs-2.66 shipped silently).
**Gap list (ranked, priced):** 1) **Multiclass candidate stability + one config line** — `max_delta_step 0.9` = the entire distance from "ships the prior" to top-19%; 2) multiclass-aware derived/discover/scorer plumbing; 3) rare-class policy (6-row TREA kills temporal splits); 4) train-only column detection (the general Descript/Resolution catch); 5) multiclass calibration guard.

## Registry corrections (row 10)
Access = mirror verified (all.zip, kaggle-api unnecessary); "Top LB ≈2.0x [U]" → 2.06702 [V] (knowledge-LB) + 1.95936 [V(S)] (original); winner method undocumented [U]; the 878k rung = clean pass.
