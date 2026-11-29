# REAL-DATA Validation — Banking Domain

**Agent:** `real-banking-agent` (REAL-DATA validation swarm) · **Mode:** MEASUREMENT ONLY — no harness/service/lib/test code was modified. All scripts and downloads live in `benchmark/real_data/banking/`; raw measurements in `benchmark/real_data/banking/results/`; consolidated results in `benchmark/real_data/banking_validation.json`.

Four real, full-size, publicly downloadable banking datasets were run through the full pipeline (profile → route → gates → findings) via the shared runner (`benchmark/real_data/runner.py`). Headerless/nameless files were run twice — raw auto-named and with the documented schema — because routing is name-based and name-dependence is a measured capability dimension.

---

## 1. What ran and where it routed

| Dataset | Rows seen/used | Variant | Routed (conf) | Expected | Correct | Seconds |
|---|---|---|---|---|---|---|
| German Credit (UCI 144) | 1,000 / 1,000 | raw auto-named (`col_1..col_21`) | **general (0.156)** | banking | ✗ | 0.76 |
| German Credit (UCI 144) | 1,000 / 1,000 | documented schema | banking (1.000) | banking | ✓ | 0.43 |
| Bank Marketing (UCI 222) | 41,188 / 41,188 | native header | banking (0.716) | banking | ✓ | 8.20 |
| Taiwan Default (UCI 350) | 30,000 / 30,000 | native `X1..X23,Y` header | banking (0.310) | banking | ✓ (low conf) | 8.98 |
| Taiwan Default (UCI 350) | 30,000 / 30,000 | documented schema | banking (1.000) | banking | ✓ | 10.18 |
| Give Me Some Credit (Kaggle) | 150,000 / 100,000 | native header | banking (1.000) | banking | ✓ | 13.33 |

**Routing accuracy: 5/6 (83.3%).** The one miss is German Credit raw-auto-named — identical bytes, meaningless column names → general at conf 0.156. Notable: Taiwan routed banking even with meaningless `X1..X23` names, but only because the *dataset name* contains "credit"/"default"/"card" tokens (conf 0.31), and Bank Marketing did **not** flip to ecommerce/marketing despite its name (banking signals `default`/`loan`/`credit_risk_indicators` won; ecommerce signals were empty).

**Speed is not a problem.** 0.4–0.8 s at 1k rows, 8.2 s at 41k, 13.3 s at 100k rows (≈5–7.5k rows/s, stdlib pipeline). Profiling sees all submitted rows; findings are computed on the first 10k only — which matters below.

---

## 2. Quirk-by-quirk honest scorecard

Atomic quirk checks: **16 caught / 6 missed (recall 72.7%)**. "Surfaced but mislabeled" counts as both caught (anomaly surfaced) and missed (interpretation wrong).

### German Credit (evaluated on the documented-schema variant)
| Quirk | Verdict | Evidence |
|---|---|---|
| Target coded 1=good/2=bad | **CAUGHT** | BNK-GATE-07 decodes the StatLog coding (AIR=0.8179 on `class`, group favorable rates 0.73/0.65/0.60/0.73); BNK-FIND-04 reports empirical event rate 30.00% (=300 bad/1000) |
| Fair lending: `personal_status_sex` | **CAUGHT** | BNK-GATE-07 [warning]: direct protected class + `age_years` proxy |
| Fair lending: `foreign_worker` | **MISSED** | Not in the gate's protected/proxy token lists; gate fired without it (nationality proxy invisible) |
| WoE non-monotonicity | **CAUGHT** | BNK-FIND-09: strongly non-monotone WoE on `duration_months` (4 reversals, 1.86 cumulative) and `age_years` (5 reversals), with a monotone_constraints vector supplied |
| 70/30 class split | **CAUGHT** | BNK-FIND-04 reports the 30.00% rate; BNK-GATE-05 correctly passes (30% is not <5%-severe) |

### Bank Marketing (bank-additional-full.csv)
| Quirk | Verdict | Evidence |
|---|---|---|
| `duration` post-outcome leakage | **CAUGHT (by the generic layer)** | `core_stat_target_leakage_auroc` [critical]: duration alone separates `y` at AUROC 0.967. **Caveat:** the banking-specific BNK-GATE-01 PASSED — it is name-blind ("no recovery/collection/charge-off columns"); the empirical catch came from the statistical screens |
| ~11% yes imbalance | **CAUGHT, biased number** | `core_stat_class_imbalance` fires on `y` but reports 3.34% positives — the findings sample is the FIRST 10k rows and the file is chronologically sorted (true rate 11.27%) |
| `pdays=999` sentinel (96.3% of rows) | **MISSED** | No gate or finding mentions `pdays`; BNK-FIND-07's sentinel rules cover only -7/-8/-9, 96/98-named-counts, days_employed>100k, age<18, prob>1, util>150% |
| Routing: banking vs ecommerce/marketing | **CAUGHT** | Routed banking 0.716; "marketing" tokens didn't flip it |

### Taiwan Default of Credit Card Clients
| Quirk | Verdict | Evidence |
|---|---|---|
| 22% default rate | **CAUGHT** | BNK-FIND-04: 22.59% sample rate (true 22.12% full-file) + ECL 168.6M with disclosed assumptions; BNK-GATE-05 correctly non-severe |
| LIMIT_BAL credit-limit semantics | **CAUGHT** | BNK-GATE-02 non-negative pass; BNK-FIND-02 uses it (utilization 37.98%, distressed 16.34%) |
| Fair lending SEX/MARRIAGE/AGE | **CAUGHT** | BNK-GATE-07: SEX+MARRIAGE direct protected, AGE proxy, AIR=0.9656 — but **only with documented names**; silent under the native X-coded header |
| PAY_0..PAY_AMT6 schema | **CAUGHT** | PAY_0 IV=0.739 top feature; pay-duly codes pooled into a [-2,-1] WoE bin; PAY_0→target r=0.30 top pair |
| Negative BILL_AMT (real credit balances) | **CAUGHT (anomaly) / MISSED (interpretation)** | BNK-FIND-07 fires on BILL_AMT1–6 but labels them "FICO HELOC sentinel codes -7/-8/-9" — wrong label for NT$ overpayment balances |
| Undocumented codes (EDUCATION 0/4/5/6 = 468 rows, MARRIAGE 0 = 54, PAY -2/-1 semantics) | **MISSED** | No rule for coded categorical domains |

### Give Me Some Credit (cs-training, GitHub mirror preserving NaN as "NA")
| Quirk | Verdict | Evidence |
|---|---|---|
| 96/98 delinquency sentinels | **CAUGHT** | BNK-FIND-07 flags all three NumberOfTime* columns ("delinquency-count sentinel >= 90 (96/98)"), interpretation explicitly names GMSC; full-file 264×98 + 5×96 rows per column |
| ~6.7% target rate | **CAUGHT** | BNK-FIND-04 reports 6.40% (sample) vs true 6.68%; zero-inflation screen flags 93.6% zeros; BNK-GATE-05 correctly passes (above the 5% severe bar) |
| Extreme utilization / DebtRatio | **CAUGHT** | BNK-FIND-07 "extreme utilization > 150%" (max 50,708; 600 rows >150%); BNK-FIND-02: DTI burden 34,915%, distressed 51.8% |
| Age as ECOA-restricted | **CAUGHT** | BNK-GATE-07 [info] caveat: 12 CFR 1002.12 permitted-but-restricted |
| MonthlyIncome 19.8% "NA" (29,731/150k) | **MISSED** | Profiler parses "na" as null correctly, but BNK-GATE-04's threshold is 50% and no moderate-missingness finding exists on the banking route — 1-in-5 incomes missing goes unremarked |
| age=0 impossible value (1 row) | **MISSED** | Row 65,696 is inside the 100k profiled rows but outside the first-10k findings sample, so the underage check could not fire |

---

## 3. Cross-cutting findings (this round's real deliverable)

1. **Routing is name-based, not content-based.** Identical German Credit bytes route general (0.156) with auto names and banking (1.0) with documented names. The router's banking keyword map contains the exact column names of these public benchmarks (`checking_status`, `credit_amount`, `seriousdlqin2yrs`, `revolvingutilizationofunsecuredlines`, `debtratio`, `default_payment_next_month`, `days_past_due` aliases) — conf 1.0 is partly schema memorization. Under Taiwan's native `X1..X23` names, capability collapses: 5 vs 9 findings, fair-lending silent, event rate misreported 5.00% (true 22.12%), ECL ≈ 0 vs 168.6M.

2. **BNK-FIND-01 target mis-pick (Bank Marketing).** The WoE/IV engine anchored on the credit-status *feature* column `default` (yes/no/unknown) instead of the real target `y`: nonsense IV=13.18 (job→default), and job/education/marital/loan/y/day_of_week/housing falsely escalated to [critical] as "post-event leakage". BNK-GATE-05, BNK-GATE-07 and BNK-FIND-04 also anchored on `default` (degenerate AIR=1.0, event rate 0.00%).

3. **Order-dependent sampling bias.** The orchestrator truncates findings input to the FIRST 10k rows, not a random sample. bank-additional-full.csv is chronologically sorted, so the imbalance screen saw 3.34% positives (true 11.27%) and the zero-inflation screen saw `previous` zero_share=1.0 (true 85.5%); GMSC's age=0 row (65,696) fell outside the window entirely.

4. **BNK-GATE-06 entity/temporal misfires.** German `duration_months` and GMSC delinquency counts + `MonthlyIncome` proposed as GroupKFold/OOT keys (none is an entity or timestamp); Taiwan's actual `ID` column is NOT recognized (token list too narrow) — the gate both hallucinates keys and misses real ones.

5. **Layer inconsistency on target tokens.** The generic sota/core screens lack `class` and `seriousdlqin2yrs` in their target token lists, so their correlation/leakage scans report r=0.0 / pair=null on German and GMSC while the banking WoE engine correctly targets them. The banking leakage *gate* (BNK-GATE-01), conversely, is name-blind and missed the strongest real leakage signal in the study (`duration`, AUROC 0.967) — the catch came from `core_stat_target_leakage_auroc`.

6. **Invisible sentinels where schemas aren't memorized.** `pdays=999` (96.3% of the Bank Marketing file), Taiwan's undocumented EDUCATION/MARRIAGE/PAY codes, and GMSC's 19.8% MonthlyIncome missingness all pass silently. The sentinel audit only knows the sentinel families it was pre-taught (HELOC -7/-8/-9, GMSC 96/98, Home Credit 365243) — Taiwan's negative BILL_AMTs get force-fitted into the HELOC label.

7. **IV>0.5 "suspicious leakage" heuristic fires on the best real feature.** checking_status (IV 0.66, German), PAY_0 (IV 0.74, Taiwan), RevolvingUtilization (IV 1.06, GMSC) — all escalated to [critical]. Defensible as caution; on real data the flag is a false alarm 3/4 times.

8. **Shared-runner gaps (recorded, not fixed):** UCI 222's zip is a zip-of-zips that `runner._open_maybe_zip` cannot open (manual nested extraction in the agent script); semicolon delimiters are not sniffed (would parse as one whitespace column — `delimiter=';'` passed explicitly); the header-sniffer eats the first data row of headerless files (German: 999 vs 1000 rows) unless `has_header=False` is forced.

9. **Robustness good:** GMSC's unnamed leading index column is profiled as column `""` without crashing; ECL assumptions are disclosed (though the ECL number is meaningless without amount columns: EL=0 for Bank/GMSC). Minor: the skew screen recommends log1p/Box-Cox for `SeriousDlqin2yrs` — a 0/1 target.

---

## 4. Verdict

On real, full-size banking data with documented schemas, the harness is **fast, stable, and genuinely strong at the checks it was designed for**: WoE/IV screening with monotonicity diagnostics (caught German's non-monotone duration/age WoE and decoded the 1=good/2=bad coding for a real AIR computation), the fair-lending gate on named protected columns, and the GMSC 96/98 sentinel audit all worked as specified. The empirical single-feature AUROC leakage screen is the star of the round — it caught Bank Marketing's `duration` leakage (AUROC 0.967) that the banking-specific gate missed.

The failures are systematic and worth fixing in the next round: (a) routing and gate capability are name-dependent — meaningful content with generic column names loses most of the domain machinery; (b) target mis-identification (`default` feature vs `y`) poisoned three downstream engines on Bank Marketing; (c) first-10k order-dependent sampling biases every findings number on chronologically sorted files; (d) token lists are inconsistent across layers, so different engines look at different "targets"; and (e) real-world quirks outside the memorized sentinel families (pdays=999, undocumented categorical codes, moderate missingness) pass silently. Quirk recall 16/22 (72.7%), routing 5/6 (83.3%), and the two conf-1.0 routes benefit from memorized schema names — honest capability is better described as "excellent on famous documented schemas, brittle everywhere else."

---

## 5. Round 5 (Fix Round) — `banking-agent-r5` re-validation on the SAME real datasets

**Date:** 2026-11-26 · **Scope:** `services/banking_harness/**` only (core P0-4 `resolved_target` metadata landed concurrently and is consumed, not owned, here) · **Raw runs:** `benchmark/real_data/banking/results/round5_runs.json` + `round5_revalidation_block.json` · **Repro:** `python benchmark\real_data\banking\08_round5_revalidation.py` (cached downloads under `banking/data/`).

### 5.1 Fixes shipped in the banking harness

1. **Engine target-guard (P0-4).** BNK-FIND-01 (WoE/IV), BNK-FIND-04 (EL/Brier), BNK-GATE-05 (imbalance) and BNK-GATE-07 (AIR) now resolve the label via `profile.metadata['resolved_target']` (core disambiguation), veto leakage-named resolutions (core resolves Freddie-style `next_payment_status` to a leakage column — banking refuses it as a label), fall back to the historic first-token match when the metadata is absent, and **refuse feature-like targets** (numeric-continuous / >10 distinct values) with a new **BNK-FIND-10 "target ambiguous" insight** instead of computing nonsense. An **IV>3 sanity bound** now flags contamination-grade Information Values as "post-outcome leakage or a misidentified target — verify the label" rather than silently reporting them as separation.
2. **pdays day-offset sentinel family (BNK-FIND-07).** `pdays`/`*_days`/`days_since`-style counters are scanned for -1 / 999 / 9999 / 99999 markers, with by-design negative day-offset columns (Home Credit `DAYS_*`) excluded and a dominance/plausibility test so legitimate long tenures don't false-fire.
3. **BNK-FIND-11 — Undocumented Category Code Audit.** Low-cardinality integer-coded columns (counts/amounts/ages excluded) are scanned for codes outside the documented range: a 0 below a 1-based domain, negative codes alongside a non-negative range (excluding the recognized -7/-8/-9 sentinels), and rare codes beyond the well-populated span (0/1-based domains only).
4. **BNK-FIND-12 — Moderate Missingness & Thin-File Screen.** The 5–50% band that BNK-GATE-04's 50% blocker deliberately ignores, with string-NA (`'NA'`/`'null'`/…) counting tolerance so literal sentinel strings are visible (the core sentinel-string finding thresholds at 20%, which GMSC's 19.8% falls under — the banking screen complements it at 5%).

### 5.2 Before/after quirk table (the previously missed quirks + the P0-4 mis-pick)

| Quirk | Round 4 | Round 5 | Evidence |
|---|---|---|---|
| **Bank Marketing pdays=999 sentinel** (96.3% of rows) | MISSED | **CAUGHT** | BNK-FIND-07: `pdays: day-offset sentinel -1/999/9999-style values=[999.0, 999.0, 999.0]` |
| **P0-4 target mis-pick** (`default` feature hijacked the target: IV 13.18, 7 false-criticals, AIR=1.0, event rate 0.00%) | MISSED (cross-cutting finding #2) | **FIXED** | core `resolved_target='y'` (candidates `['y','default']`); BNK-FIND-01 anchors `'y'` with IV=1.84 (was 13.18 job→default); false-criticals job/education/marital/loan/day_of_week/housing gone — suspicious list is now `[duration, nr.employed, euribor3m, cons.conf.idx, emp.var.rate, pdays, poutcome, month]` (duration is the genuine post-outcome leak) |
| **Taiwan undocumented category codes** (EDUCATION 0/4/5/6, MARRIAGE 0, PAY_* -2/-1) | MISSED | **CAUGHT** | BNK-FIND-11: `EDUCATION [0,5,6], MARRIAGE [0], PAY_0..PAY_6 [-2,-1]` (documented 1..4 / 1..3 / 0..8; code 4 = 'others' is documented-and-rare and deliberately not flagged). The native X-coded variant catches the same codes name-independently |
| **GMSC MonthlyIncome 19.8% 'NA'** | MISSED | **CAUGHT** | BNK-FIND-12: `MonthlyIncome missing_share=19.8%` (1,953 literal 'NA' strings in the first-10k findings sample); BNK-GATE-04 still passes at its 50% bar by design |
| German `foreign_worker` protected proxy | MISSED | **still missed** (out of Round-5 banking scope) | BNK-GATE-07 affected still `['personal_status_sex','age_years']`; token lists unchanged this round |
| Taiwan negative BILL_AMT interpretation | MISSED (surfaced but mislabeled as FICO -7/-8/-9) | **still missed (mislabeled)** | BNK-FIND-07 still labels the literal -8/-9 cells "sentinel-code -7/-8/-9"; relabeling real NT$ credit balances was not in this round's scope |
| GMSC age=0 (row 65,696) | MISSED (outside first-10k findings window) | **still missed** | The orchestrator still truncates findings input to the FIRST 10k rows (core P1 strided sampling not landed); the underage scan cannot see row 65,696 |

**Quirk recall: 16/22 (72.7%) → 19/22 (86.4%)** on the same 22 atomic checks.

### 5.3 Routing: unchanged everywhere (required)

German raw auto-named `general` (0.156), German documented `banking` (1.000), Bank Marketing `banking` (0.716), Taiwan native `banking` (0.310), Taiwan documented `banking` (1.000), GMSC `banking` (1.000) — identical industries AND confidences to Round 4 on all six variant runs.

### 5.4 Bonus improvements observed on re-run

- **Taiwan native X-coded header** now resolves target `Y` via core metadata: the event rate reports **22.21%** (true 22.12%) instead of the default 5.00%, and BNK-FIND-01 IV screening runs on the native variant too.
- **German documented schema**: the sota imbalance screen now targets `class` (core layer-consistency fix visible: `core_stat_class_imbalance` fires where the generic layer was blind in Round 4).
- Bank Marketing gate-7 AIR now computes against `y` (real group favorable rates) instead of the degenerate all-1.0 AIR=1.0 it produced against `default`.

### 5.5 Honest remaining gaps

- `foreign_worker`, the BILL_AMT mislabel, and age=0 remain open (see table).
- First-10k order-dependent sampling bias persists (Bank Marketing imbalance still reads 3.34% positives vs 11.27% true; GMSC age=0 invisible) — owned by the core P1 strided-sampling fix, not landed as of this run.
- Wall-clock rose (Bank 8.2s→22.8s, Taiwan 9-10s→16.2-17.0s): profiling attributes this to the concurrently-updated **timeseries secondary-harness perspective** (22.3s inside `_parse_sortable_timestamp`, ~500k `strptime` calls on the `month` string column), not to the banking engines — `BankingHarness.compute_real_data_findings` costs ~2.3s on the 10k findings sample (~0.6s of it the two new scans). GMSC got slightly faster (13.3s→12.7s).
