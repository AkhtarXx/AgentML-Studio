# NON-KAGGLE REGISTRY — Other-Platforms Validation Tier (Wave 5)
**Research date:** 2026-12-15 · **Researcher:** other-platforms agent (Wave-5 subagent) · **Directive:** "real data — not only Kaggle; other platforms too" · **Method:** ~8 web searches + page fetches against DrivenData official pages/repos, DrivenData community forum, the OpenML/AMLB papers, Numerai docs, and Zindi discussion pages. No code changes.

**Evidence legend (strict, inherited from COMPETITION_REGISTRY.md):**
- **[V]** = verified this session (page fetched or full snippet read) or verified in our corpus
- **[U]** = **[UNVERIFIED]** — could not be fetched/confirmed; *never* treated as a measurement anchor
- **(S)** = secondary/participant-reported source only
- Winner quotes verbatim ≤25 words, trimmed with ellipses

**Platform census (the non-Kaggle landscape, verified):**
- **DrivenData**: winner code for almost every comp is MIT-licensed in the official `drivendataorg/competition-winners` repo (50+ comps listed, fetched today [V]). Host-policing precedent: a suspect first-place entry (0.85) was removed three days after posting [V].
- **OpenML**: not a competition host — benchmark *suites* (OpenML100, OpenML-CC18, AMLB) with published per-task result tables [V]. Anchors are published framework scores, not winner write-ups.
- **Numerai**: a rolling live tournament, not an ended-comp shape — "A new round starts each day Tuesday through Saturday... 64 overlapping rounds at any given time" (Numerai docs, fetched [V]). No final leaderboards to anchor against.
- **Zindi**: ended comps with public 1st-place write-ups [V], but data downloads require an account + per-user auth token [V].
- **Zillow**: was a *Kaggle*-hosted comp — already registry row #50 in COMPETITION_REGISTRY.md; no separate entry here.

---

## CANDIDATES (7, pick-ordered)

### NK-1 · DrivenData — **Pump it Up: Data Mining the Water Table** — ⭐ THE PICK
- **Platform/dates:** DrivenData competition #7, live since Feb 2015 (forum thread created 2015-02-10 [V]); practice comp with rolling deadline — "the deadline may be extended in the future" (official page, fetched [V]); 20,321 joined as of 2026-12-15 [V]. **Honest shape note:** this is a rolling practice leaderboard, not a frozen one-day ended comp; the 2017-01 rank snapshot below is the "ended-phase" anchor.
- **Task/metric:** 3-class pump-status prediction (functional / functional needs repair / non functional) [V problem page]; scored on classification accuracy [V multi-source: "My score (based on classification accuracy) is 0.8213" (Currie [V(S)])]; majority-class baseline = 0.5431 ("No Information Rate: 0.5431", Currie confusion matrix [V(S)]; "always guessing the most common class" = 0.5431 (hassamasghar 2026 [V(S)])).
- **Data:** train 59,400×40 (values) + separate 59,400-row labels file; test 14,850 rows [V — problem page, Currie "59400 40", community posts]. **Download path verified NOW (open, no auth):** the *official host's own* `drivendataorg/pump-it-up` GitHub repo `data/` folder — raw URLs HEAD-checked today: `training_values.csv` 20,069,199 B, `training_labels.csv` 1,148,327 B, `test_values.csv` 5,016,337 B, `submission_format.csv` 324,512 B, all HTTP 200 [V].
- **Winner anchors (all [V] unless noted):**
  - Official host repo "Winning Submissions" table (fetched today): **"madRid | 0.8265 | 2017-01 | Rank 5"** and "benedekrozemberczki | 0.8264 | 2017-01 | Rank 6" — the best *host-published, code-backed* scores. madRid's full R solution is in the repo (the winner-notebook for the post-seal reality check) [V].
  - Community forum, participant posts [V]: "Score: .8247... Ensemble of 11 XGBoost models with equal weight" (matthew_brown_iowa, Sep 2016); "I used a random forest model (python)... got a score of .8181" (zlatankr, Feb 2017).
  - Current rolling-LB top ≈0.8325; a 0.8308 stacked ensemble was "#1 on the leaderboard at submission" Sep 2026, "#3 of 8,657 ranked entries as of 3 Oct 2026" [V(S) — hassamasghar.com write-up, fetched].
  - Anti-cheat lore: first place (0.85) removed by the host days after posting, Nov 2015: "place 2-18 all where in the 0.82's" (forum [V]).
- **Why picked:** every LAW-0 criterion holds — real comp, open verified data from the host's own repo, host-published winner code + scores, clear metric, tabular multiclass (the tool's home shape), small enough for a standard Colab session.
- **Depth anchor for the run:** depth = (sealed_acc − 0.5431) / (0.8265 − 0.5431), with 0.8325 [V(S)] reported alongside as the current-LB reference.

### NK-2 · OpenML — **AMLB benchmark suite tasks** (e.g., covertype 7593, adult 359983)
- **Platform/dates:** OpenML benchmark suites; AMLB published as JMLR 25(101):1-65, 2024 [V]; suites OpenML100 / OpenML-CC18 / AMLB [V].
- **Task/metric:** per-task — binary AUC, multiclass log loss, regression RMSE ("We use... AUC for binary classification, log loss for multi-class... and rmse for regression" [V, AMLB §5.1.2]).
- **Data:** e.g., adult 48,842×15, covertype 581,012×55 (7 classes) [V, AMLB appendix table]; open via the OpenML API [V].
- **"Winner" anchors (published SOTA tables, [V]):** Auto-PyTorch w/ens covertype accuracy **96.86 ± 0.41**; AutoGluon w/stack 93.35 (Auto-PyTorch paper Table 4, fetched [V]); AMLB compares "9 well-known AutoML frameworks across 71 classification and 33 regression tasks" (JMLR abstract [V]).
- **Honest fit note:** not competitions — no winner notebooks; anchors are peer-reviewed framework results on fixed public splits. A good second non-Kaggle run (depth = vs published best framework score), weaker as a "real winner notebook" story.
- **Pick #2** — open data + published anchors, but the winner-writeup reality-check (LAW 0's post-seal decomposition) is thinner.

### NK-3 · DrivenData — **DengAI: Predicting Disease Spread**
- **Platform/dates:** DrivenData #44, benchmark posted Dec 2016 [V]; winner stage 2017-18.
- **Task/metric:** weekly dengue-case count regression for two cities (San Juan, Iquitos), MAE [V benchmark blog].
- **Winner anchor:** 1st = "cse_uom_grydtech" (U. Moratuwa team) — "awarded the 1st place competing with 4000 participants around the world" (UOM newsletter, Jul-Aug 2018 [V(S)]); the host's leaderboard page shows cseuom_grydtec at public MAE 12.9760 [V]; current rolling top 10.0938 (2026 entries [V]).
- **Data:** small two-city climate panels (~24 features [V]); download via DrivenData data page (account) [U]; mirrors unverified [U].
- **Caveats:** rolling leaderboard again; small-n time-series (exercises the forecast path); winner *code* not in the winners repo (no dengai folder [V]) — winner method [U].
- **Pick #3** — needs credentials or a verified mirror first.

### NK-4 · Zindi — **ended tabular comps** (e.g., CGIAR Crop Yield 2020-21; Togo 2024; Barbados Traffic 2025-26)
- **Platform/dates:** Zindi hosts dated ended comps with public/private LBs and reveal dates (e.g., CGIAR Crop Yield: start 21 Oct 2020, close 07 Feb 21 [V]).
- **Winner anchors:** public 1st-place write-ups on zindi.world [V]: CGIAR 2021 — "cv is 1.59 - LB is 1.65" (ASSAZZIN, XGBoost [V]); Togo 2024 — "final submission is a combination of a LightGBM and Catboost model, using KNN-based features" [V]; Barbados 2026 — LightGBM + temporal features, F1-macro [V].
- **Data:** downloads require joining the comp + per-user auth_token ("the auth_token will be different for each user" — Zindi how-to, fetched [V]).
- **Pick #4** — real comps, real write-ups, but access is credential-gated today; queue for a credentials wave.

### NK-5 · DrivenData — **Box-Plots for Education**
- **Platform/dates:** DrivenData #4, DrivenData's first prize comp; completed Jan 2015; $7,500 prizes; 294 joined [V].
- **Task/metric:** multi-class multi-label classification (104 targets) over school budget line items; log loss [V].
- **Winner anchor (host-published [V]):** 1st quocnle, public 0.3665 / private 0.3650 — "My model is based on Online Learning, specifically a Logistic Regression model that uses the hashing trick" (official repo table [V]); 2nd Abhishek 0.4409, 3rd giba 0.4551 [V]; blog interview [V].
- **Data:** 14 free-text columns dominate [V] — **text modality**, outside the tabular trainer; data files behind DrivenData account [U].
- **Pick #5** — registry-only until/unless the text path is in scope; anchors verified.

### NK-6 · DrivenData — **Power Laws: Forecasting Energy Consumption**
- **Platform/dates:** DrivenData (2018-19 era); winner code repo exists in the official winners list [V: github.com/drivendataorg/power-laws-forecasting].
- **Task/metric/dates:** [U] — not verified this session.
- **Data:** [U]; DrivenData account likely required [U].
- **Pick #6** — placeholder; verify details before queuing.

### NK-7 · Numerai — **rolling live tournament** (documented, not queued)
- **Shape:** "A new round starts each day Tuesday through Saturday" — 64 overlapping rounds at any time; scores NCORR/NMMC; "Your history is permanent" (Numerai docs, fetched [V]).
- **Data:** Classic tournament datasets are publicly downloadable [U]; era-shaped (rolling stock-market eras).
- **Why not queued:** no ended comps, no final leaderboards, no winner write-ups in the competition sense — a live-ladder product exercise, not a LAW-0 anchor target. Documented honestly per the directive ("less ended-comp shaped").

**Adjacent note (ChaLearn/Codalab AutoML challenges):** the AMLB paper draws its suite from "previous AutoML papers... competitions" [V]; the original challenge data are today largely folded into OpenML hosting [U] — captured under NK-2 rather than as a separate candidate.

---

## Pick-order recommendation (stated)

1. **Pump it Up (NK-1)** — run NOW (this wave's non-Kaggle first run): all four LAW-0 criteria verified today; the winner's code is host-published.
2. **OpenML AMLB task (NK-2)** — next non-Kaggle run (open data, published anchors; thinnest winner-notebook story).
3. **DengAI (NK-3)** — small TS probe once credentials/mirror verified.
4. **Zindi tabular comp (NK-4)** — credentials wave.
5. Box-Plots (NK-5) / Power Laws (NK-6) — documentation tier until modality/details verified.
6. **Numerai (NK-7)** — never an ended-comp tier; possible live product exercise only.

**Registry honesty note:** DrivenData practice comps (Pump it Up, DengAI) have *rolling* leaderboards — "ended-phase" anchors are the host-published rank snapshots (2017-01) plus current rolling tops, both cited above. This is disclosed rather than dressed up as a frozen private-LB; the Kaggle registry's public/private conventions do not transfer 1:1.
