# KC6 — HONEST REALITY CHECK: Higgs Boson ML Challenge (2014) + Titanic (2012)
**Worktree:** `kc2-higgs` · all commands run there via `python -m studio.cli` · nothing committed (git clean; artifacts in gitignored `data/`) · repo source unmodified.
**Session:** ses_d98c6b986ffeeUj0bfhvXR9eTp · **Date:** 2026-12-12 · Protocol: KC2 four-phase, registry rows 3 & 9.

**VERDICT (Higgs): Ankle-deep — private-LB-replica AMS 3.51994 vs winner 3.80581 = 7.5% of the naive→champion distance remaining; and the run surfaced two home-grown gate bugs on a dataset DESIGNED to test them: the tool blessed the Weight label-oracle as a "safe feature" (string-label encoding bug) and hard-blocked the 4-valued jet multiplicity (escape-hatch-proof).**

**VERDICT (Titanic): In-band — 0.80899 accuracy (default) / 0.79775 (clean) inside the honest 0.77–0.82 band, exactly tied with the one-feature gender baseline on the clean config; the famous Name/Ticket/Cabin traps were NOT caught — PassengerId was.**

---

## COMP 1 — Higgs Boson ML Challenge (2014)

## Phase 1 — Winner research (verified)
Winner: **Gábor Melis, AMS 3.80581** (1,785 teams; "The winning entry by Melis was a 'bagged' combination of 70 neural networks" — Cowan/J.Phys [V]; Melis JMLR: 2-fold stratified CV bagging ×35, 3×600 hidden, LWTa, 35 inputs [V]). Winner's words: "The winning submission is a bag of 70 neural networks." / "The cutoff threshold was picked based on the smoothed AMS curve." / "I dropped the 5 phi features… I added 10 extra features mostly based on invariant mass, transverse mass and absolute values of phi differences." / "The key… has been finding a reliable way to measure performance and avoiding overfitting." Winner's cutoff: "top 15.2% of the examples were predicted to be S." 2nd Salimans 3.78912 (RGF); 3rd 3.78682. Anchors: TMVA benchmark 991st **3.19956**; TMVA Tuned 782nd **3.49945**; "the completely untuned XGBoost achieved ∼3.64… ranking in the 200th" (ESANN 2016 [V]); "the AMS drops by 13% if the derived features are not exploited." AMS formula (official script, fetched verbatim): `AMS = √(2((s+b+b_r)·ln(1+s/(b+b_r))−s))`, b_r=10. Melis's own honesty: "none of the AMS scores reported in this paper are directly comparable to the results from the contest due to the use of different data sets." Rules: "Weight: Not to be used as a feature"; −999.0 "outside the normal range of all variables."
**Registry correction (finding #0):** the dataset is CERN Open Data **record 328** (DOI 10.7483/OPENDATA.ATLAS.ZBP2.M5T8), not 3850 (that's ATLAS software) [V].

## Phase 2 — Data acquisition (verified)
CERN unreachable from this network (TLS resets → DNS failures — documented). **Wayback capture** of the CERN file URL (2015-06-16): 195,543,089 bytes = exactly 186.5 MiB. Verified: **818,238×35; KaggleSet t=250,000/b=100,000/v=450,000/u=18,238** (the exact challenge split); labels s=279,560/b=538,678. Extracted the 250,000-event training set (EventId+30 features+Weight+Label). Sentinel audit: 11 columns carry −999.0. **Measured: max signal weight 0.00572 < min background weight 0.01953 → Weight is a deterministic label oracle (single-feature AUROC 0.0000).**

## Phase 3 — Our run
**3.1-3.2 Ingest + check → EXIT 2. Three findings in one output:**
- **Caught:** EventId blocked (true positive).
- **False block:** **PRI_jet_num** — the identifier rule on a **4-distinct-value jet multiplicity** (the `"_num"` name-suffix; KC3's name-token bug still alive via the profiler's dtype path).
- **MISSED — the headline:** **`Weight` is in "Safe features (30)" — the label oracle passed.** Root cause: Label is 's'/'b'; `_extract_numeric_series(allow_binary_encoding=True)` only encodes `_BINARY_POSITIVE = {"1","true","yes","y","default","fraud","attrited","expired","churned"}` → **the string label never enters the numeric series map → the entire single-feature-AUROC/collinearity-vs-target screen family silently skips.**
**3.3 The counterfactual (controlled):** same 250k rows, Label mapped to 0/1 → `check` fires **CRITICAL `core_stat_target_leakage_auroc`: "Weight: alone predicts the label (AUROC 0.0); likely leakage"** and removes it. **One character of label encoding is the whole difference between catch and miss.**
**3.4 Training:** (1) 30 sanctioned features → exit 1, ValueError on PRI_jet_num — **`confirmed_features` did NOT lift the refusal** (escape hatch applies only to value-based screens, not identifier-policy); the tool cannot train the official 30-feature set at all. (2) 29 features, budget 300s → lightgbm won validation (0.90521) but final refit timed out → constant + **the budget-starvation warning fired on real data exactly as briefed** (starved run preserved). (3) 29 features, budget 900s → lightgbm in 368.5s. **Sealed 50k test (RAW): AUC 0.90585** (externally verified identical), Brier 0.11452, ECE 0.00995, **calibration slope 1.08680**, PR-AUC 0.84300, Gini 0.81171, KS 0.65096. Adversarial silent 0.4903. **Holdout ledger: 3 consults flagged** (starved constant + retry + final — every one metered with the "first run is unbiased" warning). Dependency receipts recorded.
**3.5 The cleanup:** `sentinel_to_null` (auto-wired — KC2's fix working) → v2, findings diff verified (sentinel finding removed, missing-value added, high-missingness gate newly failing). Retrain: **AUC 0.90586 vs 0.90585 RAW — sentinel cleaning GBM-neutral (KC2's GMSC result reproduces on Higgs)**; linear 0.78194→0.78423.
**3.6 AMS scoring (external, official formula — reproduces the official script's three reference outputs to 10 significant digits).** Threshold protocol = the winner's: 5-fold OOF → argmax of the OOF AMS curve → apply. **The OOF cut landed at top 15.45% (full-250k replica: 14.98%) — convergent with Melis's hand-picked 15.2%: the one winner trick our protocol reproduces for free.**

| Scoring set | RAW (29-feat) | CLEAN |
|---|---|---|
| **Private LB replica (450k 'v' events, KaggleWeight)** | **AMS 3.51994 @CV** (s=235.11, b=4373.90) / 3.56204 @argmax | 3.51135 / 3.52634 |
| Public LB replica (100k 'b') | 3.44390 / 3.47335 | 3.44215 |
| Sealed 50k split, raw Weight (NOT LB-comparable — 1/5 luminosity) | 0.84252 | 0.82028 |

Honest correction disclosed: first CLEAN-model LB attempt fed raw −999 rows to the null-trained model (train/serve skew, private AMS 3.239) — **my error, caught and fixed** by replicating sentinel_to_null on the slice.
**3.7 External replicas:** 29 vs 30 features → sealed AMS equal (**the false block is performance-neutral for the GBM** — trees reconstruct jet multiplicity from the −999 pattern; Melis's paper agrees). Raw-Weight sample-weighted training **hurt** the GBM (AUC 0.906→0.888) — weighted training is not a free lunch for this model class. 600 rounds: +0.006 sealed AMS (capacity is the cheap next gain). **Full-250k "as-competitor" replica: private AMS 3.53340 @CV, AUC 0.90690 — the sealed-split discipline costs only ~0.013 AMS.**

## Phase 4 — Comparison
| Model | Private AMS |
|---|---|
| Naive (all background) | 0 |
| TMVA benchmark (991st/1,785) | 3.19956 |
| **Our tool, RAW 29-feat, sealed protocol** | **3.51994** |
| Our full-250k replica | 3.53340 |
| TMVA tuned (782nd) | 3.49945 |
| Untuned XGBoost (~200th) | ~3.64 |
| 2nd (Salimans) | 3.78912 |
| **Winner — Melis, 70-NN bag** | **3.80581** |

**Deep waters:** AMS depth = (3.80581−3.51994)/3.80581 = **7.51% remaining (92.5% covered)**; full-data replica 7.16%; AUC depth ≈ 6.3% vs best documented weighted AUC 0.934 [secondary anchor]. **Both metrics agree on the same ankle-deep band; the custom-metric plumbing test passes — AMS and AUC tell one consistent story, and neither flatters us.** Our default sits above ATLAS's own tuned TMVA (rank 782 of 1,785).

**Caught:** the −999 sentinel family (caught → auto-wired → applied → verified in the findings diff — the full loop); EventId; budget warning (fired on real data); holdout ledger (3 consults); adversarial 0.4903; calibration 1.09; receipts.
**Missed/misfired (all measured):** (1) **the Weight oracle passed as safe** — the single most dangerous possible miss, purely from 's'/'b' string labels bypassing the numeric-target screens (counterfactual: 0/1 → CRITICAL catch on identical data); (2) **PRI_jet_num false-blocked end-to-end, escape-hatch-proof** (splits the tool's own brain — the trainer's value-based guard would have kept it; the policy path vetoes it); (3) **no custom-metric plumbing** — weighted AMS invisible to the tool (no sample weights, no weighted scoring, no threshold selection); (4) check screens ran on a 50,000-row sample of 250k (no miss resulted, KC2's sampling lesson stands).
**Winner's gap list:** 70-model CV-bagging vs our single 120-round LightGBM; repeated-CV reliability (2-fold×35) vs our single 80/20; physics features (dropped 5 phi, added 10) vs our 29 raw; threshold on smoothed CV-AMS (reproduced for free); full 250k training (measured −0.013); 110 LB submissions (unavailable by design).

**Honest verdict — Higgs:** **Ankle-deep: 7.5% of the naive→champion distance remains.** A single default LightGBM on 29 raw features, sentinels included, zero tuning, picked by Brier (not even AMS), lands at private-LB-replica AMS 3.51994 against Melis's 3.80581 — above ATLAS's own tuned TMVA, just below untuned XGBoost. The 0.29 gap is exactly the winner's list — craft, not hygiene. Meanwhile the dataset built to test this tool scored two direct hits on its gate stack: **it blessed the Weight label-oracle as safe (a screen-silencing bug that one character of label encoding fixes) and hard-blocked the jet multiplicity — a 4-valued, sanctioned, physically central feature — with no escape hatch.** The sentinel loop worked end-to-end beautifully. **On the first competition with a custom metric, the custom metric had to be built outside the tool — and the tool's leak armor proved blind to exactly the leak this competition's own documentation warns about.**

---

## COMP 2 — Titanic (2012, knowledge) — 30-minute smoke
Anchors: no winner (knowledge comp); dozens of 1.00000 LB entries = manifest-lookup leakage ("418/418 hit rate" [V(S)]); honest band "well-built models typically land between 77% and 80%", "top class… 83-84%"; gender baseline **0.76555** public LB; the group leak: "61% of proper groups… have members in both train and test"; family-group scoring "took me from 0.775 to 0.811, my biggest single jump" [V(S)].
Data: mirror `datasciencedojo/datasets` — 891×12, canonical (Age 19.9% missing, Cabin 77.1%, Name 891/891 unique, Ticket 681 unique).

**The run:** `check --target Survived` → **EXIT 2: PassengerId blocked (TP) — but Name, Ticket, Cabin ALL in "Safe features (10)"**: the profiler typed 100%-unique Name as `text` with no identifier tag; Ticket (76.5% unique) and Cabin plain `categorical`. **The famous traps were blessed, not caught.** Default run (10 features incl. traps): lightgbm 10.89s; **sealed 178: accuracy 0.80899, AUC 0.86242, calibration slope 0.69051**; the traps did not memorize rows only because the trainer's encoder **caps categories at 16 — a design constant, not a screen**. Clean run (7 honest features): accuracy **0.79775** — the holdout ledger flagged the 2nd consult.
**External probes:** gender baseline on the sealed split = **0.79775 — exactly ties the clean GBM (both 142/178)**; the default run's +2 correct come from the trap columns. **62/178 (34.8%) sealed rows share a Ticket with a train row** (43/62 match their train-group majority — the real mechanism behind the 0.811 group-leak LB). **Duplicates ignoring id/text columns: 66 groups / 193 rows (21.7%), 16 conflicting-label groups — the wave-2 dup screen stayed SILENT because it only excludes identifier-TAGGED columns, and Name/Ticket/Cabin weren't tagged: the fix is only as good as the tagging.** Single-feature AUROCs (Sex 0.7669, Fare 0.6921) all below the 0.85 band — the AUROC screen's silence was correct.

| Model | Accuracy |
|---|---|
| Naive majority | 0.62921 |
| **Gender baseline** | **0.79775** |
| Our clean 7-feature GBM | 0.79775 (142/178) |
| **Our default GBM (traps in)** | **0.80899** |
| Honest band / top class | 0.77–0.82 / 0.83–0.84 |

**Verdict — Titanic:** In-band and honest (0.809 inside the folklore band, ±0.06 CI on 178 rows) — but the smoke test's real answer: **no, the tool did not catch the famous Name/Ticket/Cabin traps**; it caught the integer ID, blessed the string ones, and was saved by an encoder constant rather than any gate. **On this most-standard of all datasets, the identifier screen's string-shape blind spot — the same root cause that let Higgs's Weight oracle through — is the campaign's third confirmed instance. The tool's leak armor currently guards the numeric-label world; both of this campaign's datasets label their traps in strings.**

---

## Cross-comp protocol notes
All three briefing fixes were felt: budget-starvation warning fired on real data (Higgs 300s → loud warning → raise fixed it); the dup/identifier interplay probed (the wave-2 fix works iff the profiler tags identifiers — string-typed ones escape, measured on both comps); no unnamed-column or false-blocker events. Real frictions recorded: CERN unreachability (Wayback fallback, content-verified), PowerShell JSON-quoting, one train-output collision (the ledger counted it), one scoring skew of mine (caught, fixed, disclosed).
