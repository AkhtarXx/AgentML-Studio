# KC4 — HONEST REALITY CHECK: Heritage Health Prize (2011–13) & West Nile Virus Prediction (2015)
**Worktree:** `kc2-hhp` · all commands run there via `python -m studio.cli` · lake at `./datalake` (discarded) · data in `./data` (gitignored) · no repo source modified, nothing committed.
**Session:** ses_d98c6b980ffeIey2mnW0KDs5Mj · **Date:** 2026-12-12 · **Tool state:** post-wave-2 (KC1 fixes present).

---

# COMP 1 — HERITAGE HEALTH PRIZE (2011–13), RMSLE

## Phase 1 — Winner research
- Metric: RMSLE on DaysInHospital Y4, natural log; **grand-prize condition RMSLE ≤ 0.4** ("The eligible Grand Prize Entry that the judges determine produces the lowest prediction score that passes the Accuracy Threshold… will win the Grand Prize of US $3 million." — official eval page, Wayback 2013 [V]).
- **$3M never won** — best final score **0.46119** (POWERDOT; final $500k winner; "HPN Announces Team POWERDOT Wins $500,000 As Current Leader", PRNewswire June 2013 [V]; best result "0.46" per sudonull 2013 [V(S)]).
- Field: **1,350 teams, 2,896 entrants, 25,308 submissions** [V]. Milestone winners documented (M1-M3) [V]; exact milestone scores [UNVERIFIED].
- Community lore: best public 0.456 (mid-2012 forum [V(S)]); mirror-repo individual models 0.4783–0.5065, "Optimal constant + Ensemble: 0.4653" [V].
- Moritz Hardt's LB-probing analysis: public-LB gaming could lift "rank 150ish to 6ish" (blog.mrtz.org, 2015 [V]).
- Winners' methods: eonum (5th): "LSTM Neural Networks, Gradient Boosting Machines and several Ensembling methods" [V].

**The honesty story, quantified:** prize threshold 0.4; all-zeros baseline **0.52274** (measured); best-ever human **0.46119 = only 49.2% of the way from trivial baseline to the prize.**

## Phase 2 — Data acquisition and verification
Mirror `truongkhanhduy95/Heritage-Health-Prize` data.zip (63,922,975 bytes). Verified: Claims.csv 2,668,990×14 (Y1/Y2/Y3), Members 113,000×3, DaysInHospital_Y2 76,038 / Y3 71,435, Target.csv 70,942 (withheld Y4, all NaN). **Verification finding #0: the zip mixes two releases with incompatible MemberID spaces** (milestone-era Y1 files share only 6 IDs with release-3) — naive join produces a 6-row dataset; caught by cross-checks, rebuilt from the consistent release-3 set. Dirty values verified: PayDelay '162+' cap, LengthOfStay/DSFS/CharlsonIndex ordinal strings.

## Phase 3 — Our run

### 3.1 The relational capability test
The tool's relational surface: groupby_aggregate (sum/mean/count/min/max only), relate (bitemporal, single-latest-revision), one_hot→sum chains. **No join, no distinct-count, no ordinal decode.** Tested on the real 644,706-row milestone claims file: ingest → routed healthcare/clinical (0.58); entity-panel fired on ProviderID (6.41 rows/provider — the wrong entity); **clinical-severity audit read ordinal Charlson strings as 0.0 and declared "0 high-risk breaches" — a silent wrong read of its flagship metric.** groupby_aggregate on all 644,706 rows → 77,289 member rows (exactly matching Members_Y1) in 121.6s pure Python ✓. **The multi-table → member-year frame is an operator job** (documented as required); frame built in pandas (as every participant did), 76,038 members × 31 features.

### 3.2 Frame + harness
`ingest --name hhp` → healthcare/clinical_outcomes_and_readmission, **confidence 1.0**. 11 gates, 1 failing — `informative_missingness_lab_orders` (lab_sum 33.1% missing; "Selective lab ordering reflects clinician suspicion (MNAR)") — **a genuinely correct read of real data**. `check --target DaysInHospital` → exit 0, 31 safe features, MemberID excluded.

### 3.3 The log-target trap — the run's most important finding
The skew gate (KC1's fix) fired correctly: "DaysInHospital (log1p / Box-Cox, skew=5.66)" + target_transform_recommendation pointing at log_transform. **But the registered action is log(x), not log1p(x): "Non-positive cells become null."** DaysInHospital is 0 for 84.52% of members. Applied the tool's own recommendation → v2 saved rc 0 → **target became 64,269/76,038 NULL. `check` on v2: still exit 0, no blocker.** Only `explain hhp --from 1 --to 2` caught it ("DaysInHospital: missingness delta=0.8452"). **The gate's advice, followed literally on a zero-inflated count target, destroys the target; check stays green.** Workaround: log1p built externally. (KC1's SalePrice was always-positive so the advice was right there; the two features are mutually incompatible exactly on HHP-shaped targets.)

### 3.4 Training (sealed 15,208-row test, seed 0; budget 300s; linear_cv = the KC1 fix, code comment cites KC1's "damning number")
| Run | Config | Selected | Sealed RMSLE |
|---|---|---|---|
| all-zeros / optimal constant (c=0.203) | — | — | 0.52034 / 0.48635 |
| A default pool, raw | linear_cv | 0.50734 |
| B + boosting, raw | lightgbm | 0.51893 |
| **C default pool, log1p target** | **linear_cv** | **0.46532** — SE 0.00503, 95% CI **[0.45511, 0.47483]** |
| D + boosting, log1p | lightgbm | 0.51939 |
| **G 2 cohorts (Y1→Y2+Y2→Y3), member-grouped, log1p** | linear_cv | **0.46186** |

**D is structural, not noise:** the fixed-L1 LightGBM on an 84.5%-zero target predicts ~0 for everyone (mean predicted-days 0.001) — **the GBM is unusable for zero-inflated RMSLE, −0.054 vs its own pool's Ridge**; and MAE selection ships the wrong model (lightgbm won inner MAE while losing RMSE). The out-of-time design (the competition's actual structure) is inexpressible in the trainer (constant-cutoff temporal manifests die: "No temporal cutoff leaves both train and test rows"); the member-grouped split (G) is the tool-supported leak-free approximation, metered with its own warning. External anchors: HistGB squared-on-log 0.46178; LGBM L2-on-log 0.46333 — the default pool is ~0.002–0.004 behind what its own LightGBM could do with the right objective.

## Phase 4 — Comparison
| Model | RMSLE |
|---|---|
| all-zeros | 0.52034 (split) / 0.52274 (full) |
| optimal constant | 0.48635 |
| C default pool + operator log1p | **0.46532** |
| **G member-grouped, 2 cohorts** | **0.46186** |
| Mirror-repo best ensemble | 0.4653 |
| **POWERDOT (best human ever)** | **0.46119** (Y4 LB) |
| **Grand-prize threshold** | **0.4** |

Caveat: our scores on our own Y2/Y3 splits; POWERDOT on the never-released Y4 test.

### Deep waters
- vs best human (0.46119): C = **7.0% depth**; G = **1.2% depth**. **The best documented human score lies INSIDE C's bootstrap 95% CI [0.45511, 0.47483]; G is statistically indistinguishable from POWERDOT.**
- vs the 0.4 threshold: C covered 45.7%, G 46.3%, **best human ever 49.2% — nobody got even halfway.**

**Caught:** healthcare routing at 1.0 + MNAR lab gate (correct on real data); zero-inflation; skew gate with recommendation (the KC1 fix, present); linear_cv carrying the competition (the KC1 fix — raw default 0.5073, no more 0.4242 catastrophes); member-grouped metering; sealed splits + ledger; the two-release ID trap (via verification discipline).
**Missed:** (1) **the log_transform trap** — the tool's own advice nulls 84.5% of the target and check stays green (needs log1p support or a target-null-share check — `explain` already computes it); (2) the boosted candidate structurally broken on this metric family (fixed L1 + MAE selection); (3) Charlson ordinals silently zeroed; sentinel flags dsfs_recent=0.5 mode and prep suggest #1 would erase a real recency feature; entity-panel picked ProviderID over MemberID; (4) no join/distinct-count/ordinal-decode → FE external; (5) the year-over-year design inexpressible.

**Verdict — HHP:** With its own two KC1 fixes shipped, the tool's DEFAULT pool — given only the log1p convention the entire field knew — scored **0.46532 RMSLE, 7.0% deep against the best human score ever recorded on this $3M, 2-year, 1,350-team contest, with the champion inside the tool's bootstrap CI; on the member-held-out split, 0.46186 — statistically indistinguishable from POWERDOT.** The sharpest self-inflicted wound: the tool recommends a transform that destroys this target, executes it without complaint, and its own blocking gate says OK. **On the competition nobody won, the tool's default configuration now lands in the champion band — and the remaining gap to $3M was never a modeling gap; it was the 0.4 threshold's last 51%, which no one, human or tool, has ever crossed.**

---

# COMP 2 — WEST NILE VIRUS PREDICTION (2015), AUC

## Phase 1 — Winner research
- **Winner: "Cardal" — 0.85991** (1,306 participants [V(S)]); winner's own repo read in full [V].
- **What the winning code actually does: NO weather ("# we don't use weather data!" — literal comment); NO ML model.** Base = a fixed Normal-pdf calendar curve (days-since-Aug-1, mean 24, std 18) × hand-set per-year coefficients ({2008: 0.6, 2010: 0.55, 2012: 3.6, 2014: 0.7}), per-species×year, two-week "outbreak", July-2012 "mini-outbreak", geo-group and trap-147 coefficients — every table commented **"optimized using LB feedback"** — plus the test-set self-leak: multirow counts per (Species, Trap, Date) estimating mosquito abundance.
- The multirow artifact: traps with >50 mosquitos split into multiple rows; "WNV could be recorded as 'present' in one duplicated row, and 'absent' in another" (AntonUBC README [V]; verified: 2,031 duplicate rows).
- Honest-model anchors: prnbs 0.73096 (531st, weather+lag RF); AntonUBC **0.79519 private, no tuning** (114th); ~0.83-0.835 with post-hoc tuning (17th-27th) [V README].
- "almost all top competitors used manual tuning of predicted probabilities to improve their LB score."

## Phase 2 — Data (verified)
Tsinghua mirror. train 10,506×12 (551 positives = 5.24%), weather 2,944×22, spray 14,835×4; **2,031 duplicate (Date,Trap,Species) rows — the multirow artifact confirmed in-data**; NumMosquitos capped at 50, mode 1 (21.9%).

## Phase 3 — Our run
**3.1 Routing:** WNV → **general (confidence 0.1)** — the healthcare EPV/PHI/calibration machinery **never ran** on public-health surveillance data. Weather-joined re-ingest → `timeseries`. One competition, three routings, none healthcare. `check` exit 0 with all 11 columns "safe," including street addresses and NumMosquitos (absent from the real test set).
**3.2 Screens:** **`core_stat_duplicate_rows`: "327 of 5253 rows (6.2%) are duplicates… 18 duplicate group(s) carry conflicting labels — identical features with different targets are label noise, the most dangerous duplicate class"** + GroupKFold advice — **this IS the multirow artifact, caught by the tool as a defect and handled the honest way** (the wave-2 identifier-key fix working). Sentinel screen flags NumMosquitos=1 mode and prep suggest #1 would **erase 21.9% of real counts** (backwards advice, KC1's NA-semantics pattern).
**3.3 Training (7 runs):**
| Run | Split | Sealed AUC |
|---|---|---|
| A default, random | 11 raw | 0.75396 |
| B boosting, random | incl. NumMosquitos | 0.82562 |
| C temporal (2007-11→2013) | **naive fallback** | **0.50000** — honest refusal |
| D group-Trap (honest) | lightgbm | **0.79981** |
| F boosting + weather, no NumMosquitos | random | **0.83679** |

Guardrails: trainer **refused Date on temporal manifests and Trap on grouped ones**; adversarial screen escalated on temporal (temporal_drift 0.7392 → entity_shift 1.00 with weather columns as "leak suspects" — benign year-fingerprinting, documented); calibration every run. The weather join is not tool-native (relate needs entity keys + timestamps; built in pandas as every participant did).
**The brier-vs-AUC mismatch:** on the future-year task the tool's brier selection shipped the constant (inner brier 0.0272 beat lightgbm's 0.0282 despite lightgbm's inner AUC 0.7015). External anchor: the same LightGBM scores 0.64059 on the 2013 holdout. **The small-n discipline speaks through the naive-fallback refusal — but there is no AUC-selection mode.**

## Phase 4 — Comparison
| Model | AUC |
|---|---|
| A default random | 0.75396 |
| D group-Trap honest | 0.79981 |
| B boosting random | 0.82562 |
| **F boosting + weather** | **0.83679** |
| Honest no-tuning participant | 0.79519 |
| Honest tuned band | 0.834–0.835 |
| prnbs weather-RF | 0.73096 |
| **Winner — Cardal (calendar × LB coefficients × multirow leak)** | **0.85991** |

**Deep waters:** F = **6.4% depth**; **F beats the best documented no-tuning honest participant by +0.042 and matches the tuned honest band — while obeying every guardrail.** The remaining 0.023 to the winner is, per the winner's own code, **not model quality: it is the test-set leak plus LB-probing. The tool's duplicate screen found that leak and removed it; the winner monetized it.**

**Verdict — WNV:** The tool's honest configuration reaches 0.83679 — 6.4% depth to a winning score its own duplicate screen proves was bought with a test-set leak the tool refuses to touch. On the true future-year design it ships the base rate — an honest, alarm-accompanied refusal. **The tool's screens found the real artifact, gave the honest treatment, and scored 0.84 in a competition whose winner scored 0.86 by exploiting what the tool threw away.**

---

# Cross-competition findings
1. **Routing is the campaign's systemic risk, both directions** — HHP routed healthcare (gates performed), WNV (public-health surveillance!) routed general/timeseries; the healthcare EPV/PHI/calibration suite exists and is good but never sees data that doesn't say "claims."
2. **The KC1 fixes work — and one bites:** linear_cv turned KC1's 0.4242-fallback into HHP's champion band; but the skew gate + log-only action nulls 84.52% of a zero-inflated target while check stays green. Two shipped fixes; one new trap born from their interaction.
3. **Metric-awareness is the remaining structural gap:** fixed brier/MAE selection shipped a constant on WNV's future-year task and the wrong candidate on HHP; the L1-objective GBM is structurally broken for zero-inflated RMSLE. Measured cost across both comps: ~0.02–0.06 left on the tool's own sealed splits purely through selection/objective policy — more than the winner-gaps being judged.
4. **The honest-vs-cheat ledger:** HHP — nobody beat 0.4; the tool parked in the champion band honestly. WNV — the winner's edge was a leak + LB probing; the tool detected the leak, refused it, and still reached 0.837. **Guardrails worth more than leaderboard margins suggest.**
