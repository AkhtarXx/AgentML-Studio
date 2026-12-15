# KC17 — Box-Plots for Education (DrivenData #4): The Second Non-Kaggle Competition — Multi-Output, Text-Dominated, and the Depth Convention's Hardest Case
**Platform:** DrivenData (registry NK-5, the non-Kaggle tier's second run) · **Run:** Colab standard session (12GB/2vCPU), nohup ladder + local watcher, 7.66h wall, session stopped after extraction · **Code:** main @ `dbdb4ac` (verified `git rev-parse` on the VM) · **Provenance:** community mirror `guptajianshul/reboot` DataSet.zip — all three files byte-exact vs the host's own benchmark notebook sizes, MD5-verified on the VM, 17/17 host-notebook label-count parity checks EXACT; naive anchor 1.39356 reproduces the comp's documented frequency-baseline 1.3913 (public LB, [V(S)]) to **0.2%**

## The anchors (LAW 0, all re-verified live this session)
- **Winner (host winners repo table, fetched [V]):** 1st **quocnle, public 0.3665 / private 0.3650** — "My model is based on Online Learning, specifically a Logistic Regression model that uses the hashing trick..." (verbatim, ≤25 words, trimmed). 2nd Abhishek 0.4409/0.4388 (NLP treatment); 3rd giba 0.4551/0.4534 (GBM on text-as-ids). The winner's own README: `pypy Online.py 4 0.5` → "somewhere around 0.3665 (public leaderboard)" [V].
- **Metric, exactly as the comp defines it [V]:** `multi_multi_log_loss` — verbatim from the host's own code (carried identically in THREE host repos: the benchmark notebook, `box-plots-sklearn/src/models/metrics.py`, `metrics/metrics.py`): per-category multi-class log loss with within-category probability normalization (clip eps=1e-15), **averaged over the 9 category groups** (column ranges 0-37-48-51-76-79-82-87-96-104 = the 104 `Column__Label` submission columns). Implemented verbatim as the sealed scorer (KC13 external-scorer discipline).
- **Shape [V]:** 400,277 train rows × 25 cols (14 free-text + FTE/Total floats + 9 categorical targets), test 50,064 rows, submission 50064×104. The comp's test labels were never public and no scoring path exists today (both the 2015 comp and its Dec-2022 reboot are closed) — the sealed evaluation is the tool's governed 20% split of train (80,055 rows).
- **Baseline anchors [V(S)]:** provided baseline 2.0455 (public LB); class-frequency baseline 1.3913 (Trevor Stephens recap); host benchmark NB 1.1311 (~27th), tuned LR 0.6762 (~16th).

## The ladder (sealed multi-multi log loss on the governed holdout; ledger-metered, directive-fixed rungs; tool's inner selection decides)

| Rung | Selected (all 9 targets unless noted) | Sealed score | In-distribution share of naive loss eliminated |
|---|---|---|---|
| Naive constant (class prior) | naive ×9 | **1.39356** | 0% — the anchor (comp's documented frequency baseline: 1.3913 [V(S)]) |
| (a) base | lightgbm ×9 (native categorical arbitration, logloss selection) | **0.05223** | 96.25% |
| (b) blend | lightgbm ×9 — the blend tier fitted (convex weights over inner-OOF incl. the constant) and **lost** to plain lightgbm | 0.05223 | 96.25% |
| (b) xgb | lightgbm ×9 — XGB competed and lost (inner Function logloss 0.7056 vs lightgbm 0.1195) | 0.05223 | 96.25% |
| (c) combined | lightgbm ×9 — all arms + blend; lightgbm won every target | 0.05223 | 96.25% |
| (b) mtext — the tool's native multi-output text path (word/char hashing + per-label SGD log-loss; **the winner's own method family**) | word ×104 (inner macro-AUC word 0.99729 / character 0.99462 / blend 0.99647) | **0.13501** | 90.31% |
| (b) rf (worst-case probe) | **structurally infeasible**: exit 137 (OOM-killed) at 1073s — the fixed 300-tree single-thread forest cannot fit 320k rows in 12GB | — | — |

The four tabular arms' scores are identical to 17 decimals because the pool selected the same lightgbm candidate (same seed, same split, same data → byte-identical fits); the rungs' value is the recorded honest losses of XGB and the blend tier on this shape.

**Replay:** `--verify-run` → **verified ×9** (the base rung — the primary — replays byte-identically on all nine targets).

## The headline finding: the depth convention breaks here, and the run measures why
The KC16 formula gives **depth = (1.39356 − 0.05223)/(1.39356 − 0.3665) = 130.6%** — a number >100% that is NOT an LB-equivalent and is reported as such, not claimed as beating the winner. The decomposition, measured three ways:

1. **The naive anchor reproduces** (1.39356 vs the documented 1.3913, 0.2%): data, sealed scorer and split are right, and the label marginals match the comp's test.
2. **The divergence lives in P(labels|text), by the comp's own design:** the winner documented abandoning CV because "Cross-validation had limited usefulness... due to the differences between the training and test datasets" [V] — the comp's 50,064-row test was drawn from held-out budgets with different text codings. An in-distribution random-split holdout therefore measures a different (easier) task: 0.0522 in-distribution vs 0.3665 best-ever on the shifted test.
3. **It is not leakage and not duplicates:** features were exactly the comp's 16 input columns (no id, no label columns; the trainer's leakage/identifier screens passed); the tool's own adversarial validation read AUC 0.5081 = silent; inner logloss ≈ sealed test logloss (0.1195 vs 0.1142 on Function); and removing the 6.3% of holdout rows that have exact feature-duplicates in train moves the sealed score only 0.0522 → 0.0547 (mtext 0.1350 → 0.1412). The 4.5%-exact-repeat duplicate structure is real (530 conflicting-label fingerprints) but is a second-order effect.

**The method-family inversion is the measurable consequence:** in-distribution, the tabular trainer's native-categorical lightgbm beats the winner's own method family 0.0522 vs 0.1350 (2.6×) — but on the comp's real shifted leaderboard that ranking was inverted: the hashing+SGD family won (0.3665) while the closest tabular-family entry (giba's GBM on text-as-ids) took 3rd at 0.4551. Evaluation-set shift inverts model-family rankings on this comp — a measured, backlog-worthy finding about the sealed-holdout convention itself: **comps with documented train/test shift need the comp's own split convention, which this dataset cannot express (no district/timestamp column exists in the published features), so the LB-anchored depth is honestly incomputable here.** What transfers is the naive-anchor parity, the winner-family reproduction at the tool's defaults, and the honest per-rung sealed ladder above.

## Provenance table (all verified on the VM before any training)

| File | Bytes | MD5 | Rows | Host cross-check |
|---|---|---|---|---|
| TrainingData.csv | 125,429,589 | `0ddc27d9ed0b5999767931d9b3bd68b5` | 400,277 | byte size = host benchmark notebook `ls` EXACT; label counts 17/17 EXACT |
| TestData.csv | 8,141,126 | `b1cb450b1b4208edcfe9464ca63e0c27` | 50,064 | byte size EXACT |
| SubmissionFormat.csv | 75,186,775 | `950f059cc25086dbf70959db8d3dccdf` | 50,064 | byte size EXACT; 104 columns, group sizes 37/11/3/25/3/3/5/9/8 EXACT |

Source: `raw.githubusercontent.com/guptajianshul/reboot/master/DataSet.zip` (20,103,236 B), downloaded ON the VM (never uploaded). This resolves the registry entry's [U] account-gated data note to a byte-verified mirror.

## Harness findings + routing verdict (the 400k-row full harness)
- **Routing MISROUTE (the KC16 routing-family issue, second non-Kaggle data point):** education budget line items → **industry=hr, sub_domain=attrition_retention_and_survival, confidence 0.2**. KC16: water infrastructure → ecommerce (conf 0.36). Two comps, two misroutes — the public-sector/education-finance domain branch is a priced backlog item.
- Gates: 1/7 failing (HR-GATE-05, warning: k-anonymity micro-cells in `Facility_or_Department` — an HR-domain gate firing on the misrouted domain). Findings: high-missingness columns, sentinel-value numerics (FTE/Total), extreme points (Tukey) — the same 0-sentinel family the pump run surfaced.

## What the multi-output shape exercised (paths Pump it Up didn't)
- **9 categorical outputs, one governed split:** per-target manifests over one seeded 80/20 split (partitions verified identical: 320,222/80,055) → per-target `train` runs → 104-column probability assembly in the submission format's canonical order → the host's sealed scorer.
- **The tool's multi-output text path** (`text-multilabel-train`): 104 binary labels, word/char hash-vectorization, per-label SGD log-loss — the winner's own family, run at the tool's defaults (131,072 hash features; the winner's tuned config used 4 epochs × 0.5 sample-prob [V]). Selected "word" by validation macro-AUC. 843.6s wall on 320k train rows.
- **The multiclass pool on k=3..37 targets:** `linear` reports unavailable_multiclass everywhere (documented), lightgbm softmax with native categorical code maps (14 text columns → top-1000-level code maps) — the KC16 native-categorical story carries to 6.8× the rows and 37-class targets.
- **The memory wall measured:** RF (fixed 300 trees, n_jobs=1, min_samples_leaf=2) OOM-kills a 12GB VM at 320k rows — the arm is structurally infeasible at this scale on a standard session (KC12b's "next wall" finding, now on the memory axis; a high-mem session or a `max_samples`-style knob would be the backlog item).

## Ledger + run discipline
- Holdout ledger: **5 train_final_scoring + 1 verify_replay per manifest** (9 manifests — one per target; rungs naive/base/blend/xgb/combined = 5 fits each), machine-readable in the final report JSON; every run's warnings carry the selection-after-score disclosure (first estimate = unbiased; all rungs were directive-fixed, never tuned on holdout scores).
- Budget/prework per run: ~60s prework, budget_seconds 3600, base rung ~957s/target wall. Total ladder 27,576s. All 122 artifacts (2,092 MB: per-run JSONs with per-row predictions, the 80,055×104 mtext probability matrix, manifests, configs, verifies, sealed scores, state, ledger) extracted locally before session stop.

## Disclosures / deviations
- **The depth asterisk is the finding, not a defect**: sealed scores are in-distribution; the 0.3665/0.3650 anchors are a distribution-shifted private-test leaderboard. The 130.6% formula value is reported with its decomposition and NOT claimed as an LB-equivalent (an honest scoreboard line: sealed 0.0522 replay-verified; LB-anchored depth incomputable — measured cause: the comp's documented shift; naive anchors reproduce to 0.2%).
- `text-multilabel-train` takes one text column: the 14 text fields were space-joined per the host's own `combine_text_columns` convention (deviation from the winner's per-field tokenization, disclosed).
- Header rewrite at extraction: the raw CSVs' unnamed first column (the host notebook reads `index_col=0`) named `id` — no data values changed.
- RF arm: probe-gated by design; the probe's OOM is the recorded outcome (exit 137, 1073s) — not silently dropped.
- Two cosmetic f-string bugs in the ladder's env-probe log lines (versions/SHA prints) — the install/reset commands were correct; `dbdb4ac` verified on the VM by direct `git rev-parse`.
- Both official leaderboards (2015 comp + 2022 reboot) are JS-rendered and not statically fetchable; the host winners repo table is the standings evidence [V].
- Nothing committed/pushed; all artifacts under `colab/kc17_results/` (untracked).

**Registry implications (NK-5 updated status):** data path now **[V]** (byte-verified open mirror); the "text modality, outside the tabular trainer" note measured: the tabular trainer runs it (native categorical code maps) and wins in-distribution, while the tool's own text path reproduces the winner's family — the entry is runnable end-to-end; its depth-anchoring is the documented-shift caveat above.
