# KC9 — HONEST REALITY CHECK: Bike Sharing Demand (2014) — First Real TS Comp
**Worktree:** `kc3-bike` · all numbers from commands actually run there · nothing committed.
**Session:** ses_d96001b86ffeLkggD6ffAwFsN7 · **Date:** 2026-12-13

**VERDICT: Honest-tool 0.44379 on the true competition task (+31% above the 0.33756 winner); the documented winner band fully reproduced and explained by measured increments (year feature = 41% of the gap; casual/registered decomposition = 50%; blending = 9%); the 2nd-place recipe replays to 0.34957 vs their LB 0.34821 (Δ0.0014); Wave-3's tweedie/log1p/datetime toolkit was exactly right; ONE genuine new screen gap found (numeric sum-identity leakage).**

## Headline table
| Metric | RMSLE | Note |
|---|---|---|
| Kaggle mean benchmark (replayed) | **1.58456** | **bit-exact match to Kaggle's published benchmark** [V] |
| forecast.py best classical (seasonal_naive 24h) | 0.682 | no covariates |
| Trainer honest best (tweedie p=1.25, temporal split) | **0.46959** | sealed, replay-verified |
| Trainer feature-vocab on true competition split | 0.44379 | trainer's exact LGBM params |
| + year feature | 0.40504 | **−0.039 (41% of the gap!)** |
| 2nd-place recipe replayed (public code) | **0.34957** | their LB 0.34821 — Δ0.0014 |
| Winner (Bolaka Mukherjee) [V(S)] | 0.33756 | no public writeup |
| Leak probe (+ casual, registered) | 0.02206 | **15.3× "better" than the winner — NO screen caught it** |

## Winner research
1st bolaka 0.33756 [V(S), no writeup]; **2nd Logical Guess 0.34821 with FULL PUBLIC CODE** (github.com/logicalguess/kaggle-bike-sharing-demand — an upgrade to the registry row); 3,251 teams; top-1% anchor 0.36535. The classic approach confirmed in the 2nd-place code: datetime decomposition (incl. **year**), log1p, **separate casual/registered models summed**, weather, RF+GBM blend, day-of-month CV, manual event-day fixes (Sandy, tax day, tornado...).

## Data verification [V]
GitHub mirror + UCI cross-verified: train 10,886×12 (registry [U]→[V]); test 6,493×9; 17,379 total = UCI hour.csv exactly; split rule: train = days 1–19, test = days 20–31; **every test row exists in UCI with its true count** (offline replay possible); Kaggle ≡ UCI × unit scales to ≤7.1e-15; **count ≡ casual + registered on 10,886/10,886 rows**.

## Routing
Kaggle format → **timeseries (0.5077)** ✓. **Artifact: raw UCI format routes to HEALTHCARE (0.79, icu_telemetry!)** — the `hr` column collides with the heart-rate token. Same data, wrong packaging = wrong industry.

## The 10 TS gates (all real statuses)
01 TIMESTAMP ✓ · 02 ORDER ✓ · 03 LOOKAHEAD ✓ real / **FAIL(blocker) on negative test** (random_kfold refused) · 04 ZERO-INFLATION ✓ (min count=1) · **05 FUTURE-COVARIATE FAIL(warning)** — weather/humidity blocked, propagated into the trainer's policy (confirmed_features escape worked; the block is partial — temp/atemp/windspeed escape the regex) · **06 GRID FAIL(warning)** — 29 gaps (month-end holes + 165 UCI gaps; honest `sampling_stride` recorded) · 07 PROBABILISTIC ✓ · 08 COHERENCE ✓ · 09 LLM BURDEN ✓ / FAIL on negative test · **10 SKILL-VS-BASELINE ✓ real / FAIL on negative test** (all four evidence cases verified).
**Syntetos-Boylan: Erratic (ADI=1.0, CV²=0.891)** — "log1p variance stabilization or Tweedie (tweedie_variance_power=1.25)" — **the harness recommendation was empirically the best objective (0.4696 < 0.4831 < 0.4994).** Non-stationarity finding reports the +64.8% mean shift (2011→2012 — the year signal in disguise).

## The regression path (Wave-3 toolkit)
`datetime_parts` applied ✓; `log_transform offset=1` ✓ (the KC4 knob); temporal split 8,607/2,279. All runs --verify-run verified; the holdout ledger warned on repeat consultations ✓.
**Tweedie p=1.25 beat log1p-L1 beat log1p-L2.** Adversarial 0.9706 → entity_shift on the temporal split (the split axis by construction — informational; the ≥0.95 bar promotes expected drift).

## forecast.py path
Full UCI series: 582/729 origins scored (118 incomplete_history + 29 incomplete_actuals — the real gaps, honestly skipped). seasonal_naive 0.682 best; **the ES family (SES/Holt/Damped/Comb) is structurally broken on strongly-cyclic positive series** (night-time negative extrapolations — documented, honest). Kaggle-train-only (holes): 331/717 scored, honest. **The regression path beats the best classical by 31%.**

## Deep-waters ladder (external replay on the true competition task)
R0 1.58456 (bit-exact) → R1 0.44379 → R2 +year 0.40504 (**41% of the remaining gap = one calendar part**) → R3 two-model decomposition+events 0.35802 (50%) → +RF blend **0.34957** (9%; Δ0.0014 from 2nd-place LB) → winner 0.33756 (+3.6% — [U], no writeup). **The entire documented winner band reproduced and explained by measured increments.**

## Caught vs missed
**Caught:** TS_GATE_05→trainer policy end-to-end; TS_GATE_06 grid; negative tests (03/09/10) all behave; **Syntetos-Boylan Erratic + Tweedie rec — empirically right**; holdout ledger; `registered` flagged alone (r=0.971); skew screen log1p-with-offset (the KC4 fix).
**MISSED — the genuine new screen gap:** **count ≡ casual + registered (a numeric SUM identity) caught by NOTHING.** The leak probe sealed 0.02206 with zero block — **the numeric analog of KC7's datetime target-identity hole** (which got a screen in wave 3). A sum/difference identity screen (target ≡ ±Σ features on a capped column set) is the natural wave-5 fix.

## Gap list
1. **No `year` calendar part** (datetime_parts + discover both lack it; −0.039 RMSLE measured here — the single biggest gap; the non-stationarity finding REPORTS the shift but can't express its cause).
2. No competition-split expressibility (day-of-month interleaved; forces the harder temporal cutoff for sealing).
3. No multi-target decomposition (casual/registered — the 2nd-place core trick).
4. No interaction features / event-calendar hooks.
5. forecast.py: no covariates, single seasonal period (no 168h weekly), MAE/RMSE only; ES family broken on cyclic positive series.
6. **Numeric sum-identity screen gap** (§missed).
7. Minor: adversarial 0.95 bar on temporal splits; raw-UCI routing artifact.

## Verdict
Honest tool +31% above the winner with its own vocabulary; the deep waters fully mapped (year 41% + decomposition 50% + blending 9%); the 2nd-place recipe validated the replay pipeline to Δ0.0014; the Kaggle benchmark reproduced bit-exactly. **First real TS comp validated the whole stack end-to-end: 10 gates fired (2 real failures, both correct), Wave 3's toolkit was exactly right (tweedie won, as the harness recommended), forecast.py honest on a holed series — and the campaign banked one genuine new screen gap (numeric sum identities) plus one routing artifact, both concrete, both testable.**
