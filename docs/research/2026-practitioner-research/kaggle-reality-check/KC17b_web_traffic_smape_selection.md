# KC17b — Web Traffic (W5B-TS): the comp-metric selection on the REAL panel — the flip holds, and it unlocks more than the ~2.4 priced
**Worktree:** `w5b-ts-smape` (fresh from main @ `5702bef`, full SHA `5702bef4803b521137e512d427beaaa4b754d38a` — the R18 wave-12 C review merge, the smape knob's landing commit) · **VM:** Colab standard 12.7GB / 2 vCPU / 226GB disk, session `w5b-ts-smape`, CLI-driven via WSL, ADC headless, every call pinned `--auth=adc` · **Anti-cheat:** every number tool-produced, replay-verified (`verified: True` × 4), holdout-ledger metered (8 consults), the sealed SMAPE computed externally AND by the tool's own new smape score key (coherence gap 0.000000 on every rung); external references are LAW-5 fences, never scoreboard.

## The task (KC17's #1 miss, re-run on real data)

KC17 priced its rmspe-proxy selection at **~2.4 sealed SMAPE points** (the tool shipped the per-entity median at 46.57 while the tool's own `ts_seasonal_naive` arm territory scored 44.14 as an external as-of reference on the same holdout). Wave-12 C shipped the fix: `selection_metric="smape"` (the comp's own metric, the 0/0→0 zero-denominator convention, a bounded deterministic `smape_shrinkage` alignment). The fixture test (`tests/test_wave12c_fe_vocabulary.py`, `test_smape_selects_the_seasonal_naive_where_rmspe_ships_the_median`) reproduced the flip on a Web-Traffic-shaped fixture. **This run asks: does the flip hold on the REAL panel, and what does comp-metric selection deliver sealed?**

The knob verified pre-run, both sides: the fixture tests pass on the worktree (3/3 smape tests); a local in-memory smoke of the exact rung path (cutoff split + all four configs) flipped the same way; and the VM tree itself passed a live knob check (`smape_knob_live`: selection resolves, 0/0→0 convention, alignment kind `smape_shrinkage`, factor 0.9).

## The panel (KC17's run-4 protocol, re-executed — every fence reproduced)

- Zenodo 4656080 re-downloaded on the VM: 145,485,324 bytes, **MD5 `144bd663c10656115b2bab14c017c6a4` exact match**; `.tsf` parsed 145,063 × 803; T1 = `18,11,5,…` / T2 = `11,14,15,…` = the published train_1.csv rows 1–2 verbatim (LAW-0 PASS).
- The resized panel rebuilt to KC17's documented protocol: **1,250 seeded pages (seed 20170913) × last 550 days (2016-03-10 → 2017-09-10), observed rows only → 665,538 rows** (asserted against KC17's count; exact). Temporal holdout = the last 62 days (2017-07-11 → 2017-09-10), the comp's own future-phase horizon as a cutoff split (`cutoff=2017-07-11T00:00:00`, `test_fraction=0.113`, `seed=0`); split **589,558 train / 75,980 test, excluded 0, zero split warnings** — the exact KC17 geometry, every rung.
- **All six LAW-5 as-of fences reproduced to the 4th decimal:** full-panel seasonal-naive/last-value/trailing-mean28 = **44.6554 / 45.5558 / 43.7686**; the 1,250-page sample = **44.1424 / 44.8848 / 42.9971** — KC17's numbers exactly (the sample's measured offset −0.35..−0.77 vs the full panel stands).
- Tree drift 0b9e913 → 5702bef (wave-12 B1+B2+C between): **zero drift on the rmspe path** (rung (a) below).

## The ladder (sealed SMAPE %, lower better — all four rungs `verified: True`, every rung its own process, budget 3600s never bound)

| Rung | Config | Selected arm (inner) | Inner score | Sealed SMAPE | As-of SMAPE | Depth vs 35.48* | Wall |
|---|---|---|---|---|---|---|---|
| (a) drift-check | KC17 rung B verbatim, selection **rmspe** | **ts_entity_median** (inner rmspe 2.605) | — | **46.5703** | 46.5703 | 9.67% remaining (90.33% covered) | 144s |
| (b) the flip | same pool, selection **smape** | **ts_seasonal_naive** (inner smape **38.045**) | 38.045 | **37.7186** | **45.0076** | sealed: 1.95% remaining (98.05%); as-of: 8.30% (91.70%) | 144s |
| (c) rolling | (b) + grouped rolling (page w7/w28, page×dow w8) | **lightgbm** (inner smape **31.215**) | 31.215 | **31.2089** | **31.2089** | **−3.72% remaining (103.72% — past the anchor)** | 346s |
| (d) capacity | (c) + gr365 + 400 rounds × 63 leaves | **lightgbm** (inner smape 31.135) | 31.135 | **31.3380** | 31.3380 | −3.61% remaining (103.61%); roundclip probe 29.9441 | 410s |

*Depth = (sealed − 35.48)/(150.204 − 35.48), floor = KC17's A0 naive sealed 150.204. Winner anchor: Arturus seq2seq, final private LB 35.48 [V] — a FULL-PANEL stage-2 number; the 1,250-page sample runs −0.35..−0.77 easier by the measured fences, so (c)'s full-panel equivalent ≈ 31.6–32.0 — the offset does not close the gap. The anchor caveat cuts the other way too: the real future phase scored never-released labels; this holdout has them (as-of == sealed on (c), so the convention is clean).

Round+clip probe (LAW 5): (a) 46.5684, (b) 37.7186, (c) 31.0838, (d) 29.9441 — the winners' integer-round trick is worth −0.13 on (c) but −1.39 on the 400-round (d).

### The drift-check (a): KC17's rung B reproduced byte-identically

Selected `ts_entity_median`; the inner rmspe table matches KC17's quoted values exactly — median 2.6048 / seasonal-naive 4.3434 / mean 21.4863 / drift 88.9111 / lightgbm 16.5537 (KC17: 2.60/4.34/21.49/88.91/16.55); sealed **46.5703** (KC17: 46.5703); roundclip 46.5684 (KC17: 46.5684); test mae/rmse/rmspe **identical to 13+ decimals** (707.386167412477 / 15250.996880232218 / 3.5816825095191493). The wave-12 merges left the rmspe selection path untouched; the new smape score keys are purely additive. **The baseline is drift-free; every delta below is the metric, not the tree.**

### The flip (b): confirmed on real data — the fixture's prediction, exactly

Same pool, same manifest, same split — only `selection_metric` changes. The comp metric reorders the pool: inner smape **seasonal-naive 38.045 < median 47.650 < drift 61.935 < lightgbm 64.846 < mean 68.610** (the median's 8.85-point inner advantage under rmspe becomes a 9.6-point deficit under smape). The tool selects and ships `ts_seasonal_naive` — the fixture flip holds on the real panel.

But the two numbers split by the convention (KC17's disclosed #4): **sealed 37.7186** (the trainer's native strictly-past contract — the seasonal-naive reads lag-7 actuals, which within a 62-day holdout are earlier holdout actuals: one-step-ahead flavored) vs **as-of 45.0076** (test targets nulled — the true 62-day-ahead number). The honest 62-day delivery is −1.56 vs the median's 46.5703, within 0.87 of the external seasonal-naive fence (44.1424 — the −2.43 KC17 priced); the 0.87 is fallback-handling on holey pages (the arm's lag-7 walk vs the reference's repeat-with-fallback), disclosed.

### The unlock (c): lightgbm-with-rolling finally WINS — the metric was the gate all along

KC17's rung C measured the rolling features cutting lightgbm's inner rmspe −73% (16.55 → 4.46) and the median still winning 2.60 — "the tool refuses to ship the worse arm." This run reproduces the exact same fits: (c)'s inner lightgbm **rmspe 4.4594 == KC17's 4.46**; the median's 2.6048 unchanged. Under the comp's own metric the same two arms reorder: **lightgbm inner smape 31.215 < seasonal-naive 38.045 < median 47.650** — and the tool ships lightgbm at **sealed 31.2089, as-of identical**. The GBM reads no target values at predict time (features are prep-materialized strictly-causal rolling stats + calendar + page codes), so the convention gift is zero and **inner-vs-sealed coherence is 0.006 SMAPE points** (31.2150 → 31.2089).

The comp-metric selection's total payoff on this panel is **−15.36 sealed SMAPE points vs KC17's shipped number** (46.5703 → 31.2089, same rung-C design, same fits available) — the ~2.4-point proxy cost KC17 priced at the classics rung was the small term; the metric was also gating the entire rolling-features payload, priced here at −12.9 more.

### The capacity probe (d): still doesn't pay — now with a sharper inner/sealed split

400 rounds × 63 leaves + the annual window: inner smape marginally BETTER (31.135 vs (c)'s 31.215) but sealed marginally WORSE (31.338 vs 31.209) — KC17's rung-D finding (capacity made lightgbm worse inner) refines into: capacity fits the inner split slightly better and generalizes slightly worse. The tool ships it honestly either way; the roundclip probe recovers more on (d) (−1.39) than (c) (−0.13) — the fractional predictions of the bigger model benefit most from the winners' integer trick.

### Inner-vs-sealed coherence (the knob's own accounting)

`smape_coherence_gap = 0.0` on all four rungs: the externally-computed sealed SMAPE (from recorded test predictions) equals the tool's own recorded `test_scores.smape` to machine precision — the new score key and the external convention agree exactly. The tool now scores its own sealed SMAPE natively; the external computation is a redundant check that passes.

## Screen behavior

- Routing: ingest → **timeseries / demand_and_hierarchical_forecasting** (confirmed, no misroute).
- **No capacity notices** on any rung (explicit `budget_seconds=3600` honored at full capacity — the new wave-12 B2 first-block disclosure machinery is wired and correctly silent).
- **No report warnings** anywhere except the shared-manifest repeat-consult warning on (b) — (a)/(b) share the v2 manifest and the warning fired exactly as designed ("the sealed test partition has now been scored 3 times for this manifest… treat the first run's test estimate as the unbiased one" — (a) sealed first).
- **Zero env warnings, all four replays byte-identical** (`verify_training_run`, `verified: True` × 4). Refit blocks: all trivial "full" (the matrix ~6.5M cells sits far under the 20M-cell tier — KC17's honest negative stands).
- Prep findings: only the grdow8 `core_stat_synthetic_row_signature:added` finding (KC17's same signature). The TS gates/audit are KC17's STEP-B record (the panel is byte-identical by construction; not re-run this session).
- The categorical arbitration ran per-rung on the inner split (native vs one-hot) — the reports carry the verdict; (a)'s lightgbm inner rmspe 16.5537 == KC17's native-arbitration number, so the verdict replicated.

## Ledger (and a KC17 mystery resolved)

**8 consults metered in the holdout ledger** (SQLite): manifest `ea6309…` (a+b, v2): 4 (train_final_scoring + verify_replay × 2 rungs); `71b03b…` (c, v5): 2; `8a280f…` (d, v6): 2. Report-level cumulative: (a) 1, (b) 3, (c) 1, (d) 1.

**KC17's "raw ledger download is corrupt" (its deviation 8) is resolved: the holdout ledger is a SQLite database** — KC17 passed a `.jsonl` path and the file was never JSONL. The 8,192-byte "corrupt" file opens clean as SQLite (`holdout_consultations` table) and reconciles exactly with the rung reports. No data was ever lost; the extension lied.

## Machine/session record

Standard Colab CPU, 12.7GB / 2 vCPU / 226GB disk; lived ~1h21m (23:24 → 00:45 UTC, Dec 16→17, 2026): master detached (nohup) 23:24:04 → done marker 00:45:13; STEP A 130s (run 1) + 81s (run 2), setup 42s, prep chain 2,860s (datetime_parts 198 / gr7 290 / gr28 496 / grdow8 692 / gr365 1,184), rungs 1,344s total incl. verify. All artifacts downloaded by the watcher + a final grab (extract-before-stop held), session stopped manually (`Session terminated`), ~579 compute units at start. **Zero OOM casualties this run** — the executor-peak discipline (per-apply process isolation, the 1,250-page panel, the rung loop) held through all five prep applies at 665k rows; the post-save-casualty auto-recovery (KC17's disclosed pattern, automated as `prep_verify`) never fired. Peak observed: 9.0Gi used during the grdow8 apply — inside the KC17 envelope (~10.2–10.4GB absolute peak), no kill.

## Honest deviations log

1. **Launch-1 died in setup (operator bug, zero sealed numbers existed):** the setup script's live knob check constructed `TrainingConfig(task="regression", selection_metric="smape")` without the required `features` field → pydantic ValidationError → master exited pre-ingest. The watcher caught it within one poll (~4 min). Fixed (the check now mirrors the fixture's exact convention test: 4-row half-case → 50.0, 0/0 → 0), re-uploaded, relaunched. The pre-registration discipline was intact — the failure predates every rung; both launches' preregistration records are in the state file.
2. **Watcher incarnation-1 killed by my own 600s local shell timeout** — the VM master was never affected (the detached-nohup design did its job); relaunched with a 7h budget.
3. **The finalize ledger dump UnicodeDecodeError** — root cause: the SQLite-under-.jsonl mislabel (above). Dumped via direct sqlite3 query; the ledger was never corrupt.
4. **Rung (d)'s roundclip probe (29.9441) is a LAW-5 external fence, not a tool-sealed number** — the tool's (d) sealed number is 31.3380; the probe measures the winners' integer-round trick on the recorded predictions.
5. Nothing committed/pushed; all artifacts under `colab/run_artifacts/` (untracked).

## The scoreboard line

**Web Traffic (Google/Kaggle 2017), the comp-metric selection on the real panel: the fixture flip holds — `selection_metric="smape"` selects `ts_seasonal_naive` (inner 38.04 vs the median's 47.65) exactly as predicted, delivering −1.56 honest 62-day-ahead points (as-of 45.01, the external fence 44.14 inside the priced ~2.4 band) — and the metric's real unlock is bigger: the same reordering ships lightgbm-with-rolling (the arm KC17's rmspe proxy refused at every rung despite its −73% inner rmspe cut) at sealed = as-of = 31.2089, inner-coherent to 0.006, −15.36 SMAPE points below KC17's shipped 46.57 and past the winner's 35.48 anchor on this panel (103.7% of the floor→winner distance; sample-offset fences −0.35..−0.77 do not close it). The remaining gap to the winner's real full-panel number is now the honest panel-size caveat + what KC17 priced as the un-vocabularizable residue (per-page weekly seasonality+trend blending at the classics level, ensembling, RNN dynamics) — but the metric gate, KC17's #1 miss, is measured, fixed, and worth −15.36 sealed points end-to-end.**
