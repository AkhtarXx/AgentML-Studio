# KC14e — Allstate Interaction Features (Wave-12 C #3): the Winner's Best-Single Move, Measured Through the Tool
**Worktree:** `w12d-allstate-int` @ `5702bef` (origin/main, R18 wave-12 C review merge) · **Session:** `w5b-allstate-int` (Colab high-RAM, 50.99GB / 8 CPU Xeon 2.20GHz; user compute units, CLI-driven via WSL ADC) · **Split:** KC14c parity byte-identical — the regenerated seed-42 manifest reproduces KC14's stored `manifest_hash 3f51dd89…` exactly, 150,654/37,664 · **Data:** the KC14 mirror (GitHub Architectshwet raw), MD5 `b44bbd013d84b8aafaf9d0bee279c90c` re-verified on the VM (188,318×132) · **Ledger:** 5 train consults (2 on the v1 manifest, 3 on v2) + 1 verify, all flagged with escalating warnings · **Verify:** rung (e) replay `status=verified`

## The ladder (sealed MAE; selection mae, budget 3600; anchors: naive 1809.20 · winner 1109.71 · KC14 log-trick probe 1149.20)

| Rung | Inner winner | Sealed | Depth | Δ vs KC14c (a) 1182.84 |
|---|---|---|---|---|
| (a) baseline repro | lightgbm native | **1182.839948392505** | 89.55% | 0.00 — KC14c rung (a) to all 14 digits |
| (b) + interaction_search=12 | lightgbm | **1183.1470212166023** | 89.50% | **+0.31 — worse** |
| (c) + interaction_features prep action (v2, 38 outputs) | lightgbm | **1182.4070645337263** | 89.61% | **−0.43** |
| (d) best-of=(c) + xgb + ensemble_blend | blend [0, 0, .125, .875, 0] | **1180.4890123088373** | 89.88% | −2.36 |
| **(e) (d) + scale_features=standardize** | blend (identical weights) | **1180.4840814608335** | **89.88%** | **−2.36** |

**(e) replay-verified byte-identical** (`manifest_hash f3ad8e35…`, the v2 manifest). vs KC14c's best (blend+alignment, no interactions) **1179.75 / 89.99%: +0.74**. Gap to winner: **70.77 MAE** (KC14c's was 70.04); gap to the log-trick probe: 31.28.

## The headline: the tool's interaction version does NOT harvest the winner's edge
The winner priced interactions as their best-single move; the tool's version harvests **+0.31 (search path) / −0.43 (action path)** on the single model, and the combined blend rung **nets at KC14c's own non-interaction level** (1180.48 vs 1180.12 — inside the rung-to-rung noise of KC14c's ladder). Worse, the interactions **changed the blend's composition for the worse**: KC14c's blend on raw features was [linear_cv 0.109, lightgbm 0.672, **xgboost 0.219**]; this ladder's blend on interaction features is [linear_cv 0.125, lightgbm 0.875, **xgboost 0.0**] — the xgb member, the winner's own family and KC14c's 21.9% diversifier, **earned zero weight**. Blend arithmetic: −2.72 from blend on raw (KC14c) vs −1.92 from blend on interactions (here) — the interaction columns concentrated the pool on lightgbm and DILUTED the diversification. The ~70-MAE priced gap is unchanged: capacity + the log-target transform remain the levers; interactions at tool scale are neutral-to-negative.

## The (b) disclosure block — verbatim
```
{"generated_candidates": 200, "evaluated": 200, "kept": 12, "budget": 12,
 "candidate_cap": 200, "candidates_truncated": true,
 "basis": "univariate association on the inner-validation rows only (variance share
  for concat levels, |Pearson r| for arithmetic pairs) — OpenFE-style coarse
  pruning inside the inner split; the sealed test is never consulted"}
```
**Survivors — ALL cat×cat concat, the winner's substrate confirmed** (the 200-candidate cap exhausted on C(116,2)=6,670 cat pairs before a single cont pair generated; `candidates_truncated=true` means the ×,÷ vocabulary never entered the search):
```
0.246336  cat2__cat__cat80    0.151652  cat2__cat__cat87
0.246188  cat1__cat__cat80    0.141496  cat1__cat__cat57
0.236613  cat1__cat__cat79    0.139846  cat2__cat__cat57
0.235717  cat2__cat__cat79    0.127366  cat2__cat__cat81
0.159412  cat1__cat__cat87    0.124186  cat1__cat__cat116
0.152437  cat1__cat__cat101   0.124081  cat1__cat__cat12
```
The pattern is the forum's: the binary cats (cat1, cat2) crossed with the high-cardinality cats (cat80, cat79, cat87, cat101, cat57, cat81, cat116, cat12). The 12 survivors rode the arms, 3×'d the refit matrix (39.3M → **120.4M cells**), and the sealed score got WORSE.

## The (c) action path — the KC11b gate on concat views, real-data result
38 pre-registered outputs (12 two-way concats = (b)'s survivors; 4 three-way concats of the top-4 survivor cats [cat1,cat2,cat57,cat79]; 20 ×/÷ outputs of the top-10 cont product pairs by |r| on train — cont2×cont7, cont3×cont7, …; 2 group-aggs) applied through the guarded executor as **dataset v2 (188,318×170)**:

- **`blocked: false` — the concat views tripped NO leak or identifier gate on real data.** `findings_diff: []` — no TE-fingerprint, no synthetic-row, no identifier findings on any interaction column. The only gate movement: one **warning-severity** `gen_gate_empty_or_constant` flip — the runcard names it: **`cont2_by_cat2_nunique` is a zero-entropy constant column** (our own group-agg pick was a dud; the gate caught it at advisory severity without blocking). The KC11b contract (screens see the POST-action state) held on real data: nothing to catch, nothing caught, and the one real defect flagged honestly.
- Lineage tamper evidence: content-hash in `4b106f5a…` → out `33087e65…` (entry `f3813ee9…`).
- Auto-drift receipt: 301 checks, 38 `new_column` info findings, 1 warning gate flip, 0 findings otherwise.
- v2 split: index-identical to v1 (the draw is row_count+seed only), 150,654/37,664 verified.

## Capacity — the KC14c paradox did NOT re-fire (honest report)
**No CAPACITY NOTICE on any rung.** Every refit recorded `decision=time_headroom` at full 120/31 — including (b) at **120,372,546 estimated cells** and (c)/(d)/(e) at **136,040,562 cells** (3.5× the baseline's 39.3M). The fix-8 time-aware refit plus the Colab machine's speed kept the full-capacity path everywhere (estimates 396–482s vs the 3600s budget); KC14c's (f) degradation (103.5M cells → cell_tier 20/15 → sealed 1441.65) needs a slower machine or bigger config — on this VM the interaction rungs held capacity and still didn't gain.

## Other disclosures
- **The prep-apply wall, field-measured at 188k×170: >2h wall on a fast VM.** The apply's tail is three full-data passes after the guard — version store, run-card build, and the **auto-drift receipt, whose `compare_versions` re-streams each version's CSV once per column** (~300 full 188k-row parses at this width, `data_quality.py`'s own contract note). My 7200s subprocess cap killed only the shell wrapper; the orphaned CLI **finished cleanly server-side** (save receipt + version diff written post-timeout, version registered, all verified on recovery) — the KC14d nohup/orphan-recovery pattern paid for itself again, this time against my own bookkeeping.
- **Jahrer's law re-confirmed on real data:** `scale_features=standardize` (arm-scoped to linear/linear_cv) moved the sealed blend by **−0.005** with byte-identical blend weights — GBM-dominated blends don't care.
- xgboost **3.4.1** on the VM (KC14c ran 3.2.0; the artifact dependency stamp gap noted there persists — env-level stamp here).
- Ledger: v1 manifest consults (a)=1→(b)=2; v2 manifest (c)=1→(d)=2→(e)=3 (separate manifest hash = separate counter); +1 verify replay. Escalating "sealed test has now been scored N times" warnings fired at every N≥2.
- Wall: (a) 620s, (b) 966s, (c) 1008s, (d) 1846s, (e) 1847s (+prework 110–218s each; the Colab machine is ~2× the KC14c local box).
- Session ops: 1 DNS flake (no-op — the detached master kept running); setup bug caught at t=10.8s (pydantic v2 `FieldInfo.le` — fixed behaviorally, 13-refused/12-accepted, relaunched); my verify-log `json.loads` bug mislabeled the verify as FAILED after it had already written `status=verified`; the apply timeout + orphan completion above. Nothing committed/pushed.

## Verdict for the campaign ledger
The winner's interactions edge is **not reachable through the tool's current interaction vocabulary at this capacity**: the search path (200-candidate cap, univariate inner-CV pruning, ≤12 survivors) is honest, disclosed, leak-screened — and nets +0.31 MAE. The action path (explicit pairs, 3-way + arith + group-agg, materialized + gated) nets −0.43 on the single model but dilutes the blend (xgb weight → 0). The remaining ~70-MAE gap to Bishwarup still decomposes as KC14 priced it: **capacity + the log-target transform** — with interactions now measured as the third term and found ~0 at tool scale.
