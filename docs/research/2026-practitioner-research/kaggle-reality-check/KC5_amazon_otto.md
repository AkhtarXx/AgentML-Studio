# KC5 — HONEST REALITY CHECK: Amazon Employee Access (2013) + Otto Group Product Classification (2015)
**Worktree:** `kc2-hrotto` · all commands run there via `python -m studio.cli` · nothing committed · repo source unmodified.
**Session:** ses_d98c6b961ffeDvDU6koQAfV1TO · **Date:** 2026-12-12 · Protocol: KC1/KC2 four-phase.

---

## PART 1 — Amazon.com Employee Access Challenge (2013): binary AUC, 32,769×10, ALL CATEGORICAL

### Phase 1 — Winner research (verified)
Winner: **Paul Duan & BS Man, 0.92360 AUC** (1,686 teams [S]). Winner method: "an ensemble of linear and tree-based models that were each trained on a slightly different feature set"; features "extracted by cross-tabulating each categorical variable so as to get an idea of how rare each combination is"; "I chose to treat the problem more as an outlier detection problem"; stack combined via FWLS ("combined by using their output as an input for a modified linear regression"); blend "2/3 Paul's model and 1/3 Benjamin's" (pyduan/amazonaccess README); "fine tuning … didn't seem as critical in the context of ensembles" (all Kaggle blog Q&A, Aug 2013 [V]).

### Phase 2 — Data (verified)
Kaggle public dataset mirror `lucamassaron/amazon-employee-access-challenge` [V]. train 32,769×10; test 58,921×10. ACTION: 94.21% approved / 5.79% denied. Cardinalities: RESOURCE 7,518 · MGR_ID 4,243 · ROLE_FAMILY_DESC 2,358 · ROLE_DEPTNAME 449 · ROLE_TITLE 343 = ROLE_CODE (perfect 1:1 bijection). Full-row dups: 0; MGR_ID-excluded dups 2,373 (7.2%), zero conflicting labels.

### Phase 3 — Our run
**3.2 THE ROUTING QUESTION: the HR harness does not see its own home competition.** `harness amz --refresh` → **industry=general, confidence 0.0** — all seven industries scored 0.00; rationale verbatim: "Highest domain score (banking=0.00) is below minimum confidence threshold (0.20); routing to GENERAL fallback harness." Cause (classifier.py): the `_HR_KEYWORDS` vocabulary is people-analytics; `MGR_ID` fails "manager_id" (not a substring), `ROLE_FAMILY` fails `job_family`; ACTION/RESOURCE/ROLE_CODE match nothing. **The one true HR competition on Kaggle speaks access-control vocabulary the HR harness does not know.**
Generic findings that fired: skew/Box-Cox on ACTION (the 0/1 target!) and four ID columns; duplicate-rows warning keyed with MGR_ID excluded; **entity-panel split risk on MGR_ID — 2.90 rows/entity, 65.5% overlap — the one genuinely correct catch**; sentinel screen flags legit dominant category codes (ROLE_ROLLUP_1=117961 on 65.7% — the mode, not a marker); Tukey on ID columns.
**3.3 `check` → EXIT 2, blocked on MGR_ID** ("High-cardinality surrogate identifiers memorize rows") — identifiers ['MGR_ID'], entity advice "group by 'MGR_ID'", safe features (8). No AUROC leakage screen fired (correct — value AUROCs all ≈0.5; signal lives in per-category rates).
**3.4 `prep suggest`:** correct: drop_leakage_columns [MGR_ID], dedupe_rows. **Misfires:** three sentinel_to_null suggestions recoding legit dominant codes (117961, 290919, 117906) to null; **parse_dates on ROLE_TITLE and ROLE_CODE (the profiler typed 6-digit integer codes as dtype datetime/tag temporal)**; a chronological split suggestion on ROLE_TITLE. "Following the suggestions as emitted would corrupt this dataset."
**3.5 The trainer cannot use MGR_ID — and the error's own remedy doesn't work:** `confirmed_features: ["MGR_ID"]` → identical ValueError — **the escape hatch is implemented only for value-based leakage screens, not for what_to_ignore domain rules.**
**3.6 RAW (8 features, random split, competition-comparable):** lightgbm selected 22.52s; sealed 6,554-row test: **AUC 0.83383** · PR-AUC 0.98454 (94.1% prevalence) · Brier 0.04672 · **calibration slope 1.44094 / intercept −1.13378 (miscalibrated — shipped without a warning)**. Adversarial silent 0.5042; replay verified byte-identical.
**3.7 Categorical encoding, answered from the artifact:** the 16-category cap **never fires** — `_fit_encoder` types a column categorical only when <85% non-numeric; all 9 role columns are integers → every ROLE_* column took the numeric path (scale/center/clip). [EXTERNAL] native-categorical LightGBM: 0.84988 (9 feats) — the encoding policy costs ~+0.016 AUC.
**3.8 GROUP variant (tool's own discipline, split by MGR_ID, 0 test managers in train):** lightgbm sealed **AUC 0.69305** (well-calibrated: slope 0.917). **The random-split number is +0.14 AUC of manager-memorization inflation — the tool's entity warning quantified by its own two runs.**
**3.9 External checks:** replica of the tool's exact encoding + config reproduces the sealed AUC **exactly (0.83383)**; sklearn ROC AUC on exports matches to 16 decimals. Train-fit count/rarity encodings (winner's direction): 8+counts 0.83784, 9+counts 0.84246; naive pair-counts **backfire** (0.77154 — unseen pairs shift to 0). Bootstrap SE 0.01211, 95% CI [0.80868, 0.85606] — the winner is ~7.4 SEs out; the gap is decisively real.

### Phase 4 — Comparison
| Model | AUC |
|---|---|
| Naive | 0.50000 |
| Tool linear | 0.51429 |
| **Tool GBM, GROUP split (honest, unseen managers)** | **0.69305** |
| **Tool GBM, RAW split** | **0.83383** |
| [EXT] native-categorical, 9 feats | 0.84988 |
| [EXT] + count/rarity features | 0.84246 |
| **Winner — Duan & Man ensemble** | **0.92360** |

**Deep waters:** RAW gap 0.08977 → **21.2% depth**; GROUP → **54.4% depth**. First comp where the default stack is decisively beaten (~7 SEs). The winner's 0.09 was bought with cross-tab rarity features + FWLS stacking + a 2/3-1/3 blend; cheap count probes recovered only ~0.009; the pair-count trick *lost* 0.06.

**Caught:** entity-panel split risk on MGR_ID (priced memorization at +0.14 AUC — the single most honest number in the run); identifier-key exclusion; zero leakage FPs; full lineage/metering/replay.
**Missed/misfired:** HR routing 0.00 on its home comp; Box-Cox/sentinel/Tukey screens on category codes; ROLE_TITLE/ROLE_CODE typed datetime → chronological-split suggestion; MGR_ID untrainable with a broken escape-hint; RAW-run calibration slope 1.44 unflagged; no categorical encoding path; no FE loop (the winner's entire method).
**Gap list (ranked):** 1) HR vocabulary blind spot; 2) categorical-feature handling; 3) feature-engineering path (count/rarity/cross-tab); 4) real `confirmed_features` escape for domain-rule blocks; 5) suggest-engine safety on all-categorical data; 6) calibration warning for slope ≫1.

**Verdict — chest-deep on home turf.** 21% depth (54% under the honest entity split); the deeper failure is upstream: the HR harness scored zero on the one unambiguous HR competition, and generic findings misfire on categorical IDs. The entity-split discipline (+0.14 inflation quantified) and the leakage silence still worked.

---

## PART 2 — Otto Group Product Classification (2015): multiclass (9), log loss, 61,877×95

### Phase 1 — Winner research (verified)
Winner: **Titericz & Semenov, 0.38242 multiclass log loss** (3,507 teams). Architecture: **3-layer stacking — 33 layer-1 models** (each 9 probability outputs) → layer-2 XGB+NN+AdaBoost over 33×9 OOF + engineered sets → layer-3 weighted average; 4-fold; model families incl. XGBoost (raw+log1p), RF, ET, kNN, NN, logistic + **t-SNE to 3 dims** (writeup snippets [V]; corroborated by multiple secondary sources). Host NN benchmark: valid loss **0.5315** (ottogroup repo [V]).

### Phase 2 — Data (verified)
Found Kaggle public dataset mirror `msandipan98/otto-group-product-classification` (no auth; provenance [S], all canonical checks pass). train 61,877×95 (`id, feat_1..feat_93, target`); test 144,367×94; 206,244 products total ("more than 200,000" [V]). Class shares: Class_2 26.1% … Class_1 3.1%.

### Phase 3 — Where the tool breaks
**3.1** Ingest/harness: general/confidence 0.0 (anonymous feat_*); skew screen recommends **log1p on the count features — the one suggestion matching what the winners actually did**; zero-inflation (feat_6 98.2%); collinearity max r 0.8305; **"Primary Metric" mis-picked as feat_1** — the 9-class string target invisible to the numeric summary. `check` → exit 2 blocked only on `id` (correct); structurally fine — the binary assumption lives deeper.
**3.2 THE KEY TEST — the trainer does not do multiclass. THE HEADLINE.**
`train otto` → **`ValueError: classification requires two training classes and no unseen evaluation label`** (exit 1) at `studio/trainer.py:243` `_target` — hard-gated to exactly 2 labels; `TrainingConfig.task` has no multiclass variant; `scores()` is binary-only (AUC/PR-AUC/calibration-logit). **No code path in the governed pipeline can fit a 9-class target.** The refusal comes after **111.7 seconds** of harness/profiling passes; the CLI surfaces only the one-line error.
**3.3 Ungoverned side paths** (tool code, outside lake/harness/ledger): `multiclass-train` (median-impute + scale; logistic C-grid + shrinkage-LDA + class-prior; log-loss selection): **selected logistic_c10, inner log loss 0.63689**. `multiclass-histogram` (LightGBM multiclass): **emits argmax class labels, not probabilities** → structurally incompatible with a log-loss competition.
**3.4 Sealed external scoring (12,375-row holdout from the tool's own manifest):**
| Model | Sealed log loss |
|---|---|
| Class-prior constant | 1.94485 |
| OvR logistic (sklearn C=1) | 0.65913 |
| Tool side path `multiclass-train` (logistic_c10) | **0.61691** |
| Multiclass LightGBM (trainer's own GBM config mirrored) | **0.49853** (raw = log1p) |
| **Winner — 33-model 3-layer stack** | **0.38242** |

Bootstrap on the LGBM probe: SE 0.00705, 95% CI [0.48410, 0.51187] — the winner ~16 SEs below the best single-model probe; the 33-model stack bought 0.116 log loss over a default GBM.

### Phase 4 — Deep waters
A single multiclass GBM at the trainer's own defaults: **(0.49853−0.38242)/(1.94485−0.38242) = 7.4% depth** — same shape as KC2. **But the governed tool's actual depth is UNDEFINED: it cannot produce a number at all.** The ungoverned logistic side path = 15.0%.

**Caught:** id exclusion; the log1p transform advice (matches the winners); zero-inflation/collinearity screens true; loud refusal, no silent binary-collapse.
**Missed:** no multiclass in the governed pipeline (headline); "Primary Metric" mis-pick; leakage/correlation screens no-ops against a string target; histogram path emits labels not probabilities; side paths carry NO governance (no harness findings, no holdout ledger, no receipts).
**Gap list (ranked):** 1) **Multiclass support in the governed trainer** (multiclass task type; softmax LightGBM — 4.6 supports it natively as the histogram path proves; multiclass log-loss selection; per-class calibration; or govern the side paths); 2) side-path probability emission; 3) harness target handling for string multiclass targets; 4) multiclass-aware screens; 5) [shared] categorical encoding + FE paths.

**Verdict — the wall, honestly mapped.** The campaign's first multiclass competition stops the governed pipeline at a one-line ValueError 111.7 seconds in, with no governed alternative. The ungoverned logistic path would place mid-pack (15%); a mirrored multiclass GBM reaches 7.4% — ordinary tabular craft — but neither number is the tool's. **Registry row 11's purpose ("benchmark for our probability calibration") is unfulfillable today — a fact about the tool, not the competition, and it is the #1 gap.**

---

## Cross-campaign takeaways
1. **Routing:** two for two at confidence 0.0 — anonymous/ID-schemed data is invisible to every domain vocabulary, including HR's own home competition. Deep-water comps are exactly the ones with weird schemas.
2. **The rails held everywhere they applied:** correct row-key/entity exclusions, zero leakage FPs, metered holdouts, exact replay (replica reproduced the tool's AUC to 16 decimals), honest split-inflation warnings (+0.14 AUC measured).
3. **The craft gap is real and measured:** 21% depth (Amazon RAW), ~16 SEs (Otto) — rarity features and stacking are not hygiene the tool can automate.
4. **Where the tool actively misleads today:** all-categorical data (sentinel/parse-dates/temporal-split suggestions; Box-Cox on the target), the MGR_ID escape-hint that doesn't work, and multiclass's absence. Each is exactly the terrain of the next registry comps (SF Crime, Prudential, Shelter, Walmart Trip — all multiclass).
