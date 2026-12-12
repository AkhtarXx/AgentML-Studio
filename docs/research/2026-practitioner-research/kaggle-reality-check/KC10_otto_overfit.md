# KC10 — WAVE 2: Otto Re-Run (the wall validation) + Don't Overfit! II (the tiny-data gauntlet)
**Worktree:** `kc3-otto` (Wave 3+4 fixes merged; tree clean, nothing committed) · all runs via `python -m studio.cli` · data in `data/` (gitignored).
**Session:** ses_d96001b88ffeRF03ueKv5PCkgL · **Date:** 2026-12-13 · Protocol: KC four-phase, [V]/[U]/(S) discipline.

---

## PART 1 — OTTO RE-RUN: THE WALL VALIDATION

### The headline
| Step | Result |
|---|---|
| check | exit 2 blocked on `id` only — **the string 9-class target causes NO crash in any screen** |
| train (boosting=true, 600s) | **exit 0 — selected=lightgbm, selection_metric=logloss, 9 classes; sealed logloss 0.5062744523**, accuracy 0.81293, **per-class Brier shipped** [0.0174…0.0750]; prework_seconds 107.38 surfaced; 269.9s |
| verify_training_run | exit 0, verified — byte-identical replay |
| holdout ledger | Metered both consults; the "2 times" warning fired verbatim |
| adversarial | silent, AUC 0.4972 |

**THE WALL IS DOWN ON REAL DATA.** The exact dataset/protocol that killed the trainer at 111.7s now produces a governed, metered, replayable multiclass run. Probability vectors row-sum exactly 1.0; sklearn recomputes the sealed logloss to 5 decimals.

### Deep waters vs KC5 (sealed 12,375 rows)
| Model | KC5 | This run |
|---|---|---|
| Class-prior | 1.94485 | 1.95464 |
| Mirrored GBM | 0.49853 | 0.50613 |
| **Governed trainer** | *impossible* | **0.50627** |
| Host NN benchmark | 0.5315 | 0.5315 |
| Winner (33-model stack) | 0.38242 | 0.38242 |

- **Does the governed run beat KC5's external probe (0.49853)? No — 0.50627 vs 0.49853 (+0.0077), but the difference is SPLIT NOISE**: my bootstrap CI [0.49310, 0.51992] contains 0.49853; KC5's CI contains 0.50627; and my mirrored GBM on MY split = 0.50613 vs governed 0.50627 (**Δ 1.4e-4 — parity proven**). The governed pipeline delivers exactly the ordinary-GBM number.
- **The tool beats the host's own NN benchmark (0.5315)** — a sentence KC5 could not write.
- Depth: **7.88%** — same "ordinary tabular craft" depth, now owned by the governed tool. Wave-3's fixture number (0.43368) was optimistic; the direction held, the magnitude did not (~0.07 fixture-vs-real gap, now measured).
- The 0.116 the winner bought with 33 stacked models remains untouched.

**Missed:** (1) **default-config multiclass silently ships the class prior** (boosting unset → naive only → 1.95464, zero warnings after 110.6s pre-work — a starvation-pattern trap); (2) harness "Primary Metric" still feat_1 (KC5 gap #3, open post-Wave-4); (3) no multiclass target screens; (4) multiclass_histogram still emits labels not probabilities; (5) side paths ungoverned.

**Verdict:** The campaign's #1 bug is fixed where it matters — real data, full protocol, exit 0, parity with the external probe at 1.4e-4, host NN beaten, replay byte-identical. The remaining Otto gaps are upstream visibility, not the trainer.

---

## PART 2 — DON'T OVERFIT! II (2019): the 250×300 gauntlet

### Winner research
1st: **Zach Deane-Mayer, private 0.886 (public 0.923)** [V — full writeup fetched]. Method: **leaderboard probing** — "I started a dedicated effort to submit every individual variable as a single submission"; 300 probed AUCs → Eureqa-discovered shrinkage → shrunken-coefficient LINEAR model; his 50-variable backup beat his 300-variable main. 2nd: Deotte 0.87 "The Mathematics of AUC/LB-Probing". 3rd: danzel "This is how you place 3rd without probing" — the honest no-probe anchor ≈0.87. Registry row 8's winner score updated: [U] → **[V] 0.886**.

### Data arbitration (a provenance cautionary tale)
Two mirrors disagree on ALL 301 columns. Arbitrated by the WINNER'S OWN reproduction numbers (his code's train AUCs): `buckeye17/dont-overfit-ii` = genuine [V]; the winner's own blog-hosted train.csv = **not the competition file** (fails his own arbitration). Test 19,750×301 verified; the "test repeats train" lore FALSE at feature level [V — measured].

### The run
- 250×302, general routing; check exit 2 (id only), 300 safe features, **zero leakage findings (correct — features are independent noise)**.
- train (boosting, 300s): `selected=linear` (brier). **Inner: lightgbm brier 0.26847 — WORSE THAN THE CONSTANT (train AUC 1.00000 memorization!) — brier selection REJECTED it.** Sealed 50 rows: **AUC 0.72049**, calibration slope 3.42 (unflagged). 12.5s. Zero warnings. Replay verified.
- **The discipline held where it applied: selection saved +0.083 AUC** (GBM would have sealed 0.63715) — exactly the overfitting screen the registry row hoped to probe.

### THE NEW BUG — adversarial validation silently dead on wide-tiny continuous data
The DOI run reports `adversarial: unavailable` — no note, no exception. **Reproduced and isolated: the lake hands `shift.compare()` STRING-typed rows; string columns with >100 distinct values are classified "identifier_like_skipped" (shift.py:106); all 300 features have 231–249 distinct → every column dropped → empty matrix → silent AUC=None.** With float-typed rows the same function computes AUC 0.4736. Otto's adversarial worked ONLY because its count features have ≤100 distinct values (itself a typing artifact). **This kills the screen on ANY anonymous float data (KC2/KC3-style banking!) — the widest-impact finding of the two runs.**

### Deep waters (n=50; winner 0.886 private)
| Model | Sealed AUC |
|---|---|
| Naive | 0.50000 |
| **Tool (governed linear)** | **0.72049** (CI [0.562, 0.863] — noisy at n=50, honestly bounded) |
| sklearn L2 logistic C=1 | 0.78993 (the solver gap: fixed-160-iter GD underconverges on 200×300) |
| GBM if shipped | 0.63715 |
| Winner (LB-probing) | 0.886 |

- Depth: **42.9%** vs winner (40.4% vs the no-probe 3rd ≈0.87). At 50 rows the CI can't separate tool from sklearn (Δ 0.069 < 1 SE).
- **The winner's method is structurally forbidden by the tool's own one-submission rule — correctly.** The no-probe ceiling (~0.87) is the honest target; the remaining gap is solver craft + information the tool deliberately forgoes.

**Missed:** (1) **adversarial typing bug** (the new one); (2) **no small-n instability screens at all** (grep-confirmed; nothing fired at 50 sealed rows); (3) calibration slope 3.42 unflagged (KC5 gap #6, open); (4) skew screen misfires on exact-N(0,1) data; (5) no wide-tiny guidance (n_features > n_rows → linear-first).

---

## Cross-campaign takeaways
1. **The Wave-3 multiclass fix is REAL on real data** — parity proven, host NN beaten, per-class calibration shipped, ledger metered.
2. **Two KC5 gaps closed, three open, one new** (default-config prior-ship silence).
3. **The adversarial typing bug generalizes dangerously** — silently dead on any >100-distinct continuous data; the screen's home terrain is where it's blind.
4. **Pool-level selection discipline is the tool's most reliable asset** — Otto: logloss selection over a 1.96-vs-0.52 gap; DOI: brier selection rejecting memorization (+0.083 AUC saved). Zero wrong selections, zero leakage FPs, exact replays — both runs.
5. **Registry updates earned:** row 11 purpose fulfillable; row 8 winner [V] 0.886.
