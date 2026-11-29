# Banking Domain Benchmark Report — `banking-agent`

**Mission**: benchmark the banking harness (`services/banking_harness`) against famous
industry datasets (realistic schemas, 8–20 rows, 8–14 columns) with flaw-injection ground
truth, fix every weakness found in the domain code, and log anything requiring core changes.

**Round 3 (`banking-agent-r3`)**: implemented the five research P1 items — monotonic
quantile WoE/IV engine (+`BNK-FIND-09`), PSI/CSI chronological drift (`BNK-FIND-08`),
ECOA/Reg B fair-lending gate (`BNK-GATE-07`), PD calibration & EL hygiene in
`BNK-FIND-04`, and multi-day structuring aggregation + alert-budget metrics in
`BNK-FIND-03` — each proven by a new flaw-injected fixture with negative controls.

**Round 7 (`banking-agent-r7`, wave 2 P1.11 + master-report section-3 fact-fixes)**:
four new findings — `BNK-FIND-13` PaySim-class balance-encoded label leakage +
generic `near_perfect_separation` KS warning (Wynants BMJ 2020 basis), `BNK-FIND-14`
accepted-only selection bias (Ehrhardt 2021; arXiv 2606.18479), `BNK-FIND-15` label
maturity, `BNK-FIND-16` `model_tier_hint` (PRA SS1/23) — plus the GMSC 96/98
both-present sentinel pair on `BNK-FIND-07`, the lane-F14 citation on `BNK-FIND-11`,
PSI convention labeling with bin counts + chi-square-scaled p-values on
`BNK-FIND-08`, and the regulatory fact-fixes (SR 11-7 superseded-only, Lewis-1994 PSI
convention, CFPB circulars withdrawn-with-duty-surviving, four-fifths as EEOC/UGESP
screening convention, IV>0.5 as community convention). Eight new test functions with
negative controls cover each trigger.

**Test file**: `tests/test_swarm_banking.py` — 35 test functions, **361 static assert
statements** (**706 executed assertion checks** per green run: the 13-assert shared
`_assert_core_routing` helper runs for each of the 20 datasets). **35 passed, 0 failed, 0 xfail.**

```
python -m pytest -p no:cacheprovider -q tests/test_swarm_banking.py services/banking_harness   # 42 passed
python -m pytest -p no:cacheprovider -q services/banking_harness      # 7 passed (baseline still green)
```

Legacy sections re-verified after Round-3 changes (all green, read-only): `services/banking_harness`
(7), `tests/test_sota_banking_ecommerce_30.py` + `tests/test_real_world_behavior_matrix.py` +
`tests/test_end_to_end.py` (53), `services/router_service` (10).

---

## 1. Datasets built (20/20 routed to banking, banking score strictly dominant in every case)

| # | Dataset (modeled after) | Rows × Cols | Sub-domain | Injected flaw | Detection channel |
|---|---|---|---|---|---|
| 1 | `amex_credit_default` (Kaggle Amex Default) | 12×9 | credit_risk_and_default | Repeated customer statements (panel) | BNK-GATE-06: "Repeated entity rows … MUST enforce GroupKFold"; FIND-03 max-records-per-entity=3 |
| 2 | `home_credit_default_risk` (Kaggle Home Credit) | 12×11 | credit_risk_and_default | EXT_SOURCE_1 58% missing + DAYS_EMPLOYED=365243 | BNK-GATE-04 fail on EXT_SOURCE_1; **BNK-FIND-07** sentinel flag |
| 3 | `ieee_cis_payment_fraud` (IEEE-CIS) | 20×11 | transaction_fraud_and_aml | Extreme imbalance (fraud_rate=3.5% via metadata) | BNK-GATE-05 fail → PR-AUC / top-4% guidance, not ROC-AUC |
| 4 | `lending_club_p2p` (LendingClub tape) | 12×11 | credit_risk_and_default | `recoveries` + `charge_off_date` post-default leakage | BNK-GATE-01 blocker + what_to_ignore + BNK-FIND-01 critical IV |
| 5 | `give_me_some_credit` (Kaggle GMC) | 12×10 | credit_risk_and_default | 96/98 count sentinels, age=0, RUOUL=3210 | **BNK-FIND-07** impossible/sentinel audit |
| 6 | `default_of_credit_card_clients_taiwan` (UCI) | 12×12 | credit_risk_and_default | No entity key → GroupKFold impossible; real-schema SEX/MARRIAGE protected classes | BNK-GATE-06 fail: "No customer entity ID …"; **BNK-GATE-07** fires on SEX/MARRIAGE (AIR=0.33) |
| 7 | `german_credit_statlog` (UCI Statlog) | 12×12 | credit_risk_and_default | None — clean specificity control; `class` 1=good/2=bad | Gates 01/02/05 green; event rate decoded to 33.33% (coding fix); Round-3 negative controls: GATE-07 passes-with-info on `age`, no PSI fire, FIND-09 insight |
| 8 | `ulb_credit_card_fraud_paysim_graph` (ULB/PaySim) | 12×11 | transaction_fraud_and_aml | `fraud_confirmed_after_review` post-outcome column | BNK-GATE-01 blocker + ignore quarantine + FIND-01 critical; **Round 7: BNK-FIND-13 CRITICAL on the PaySim balance signature itself** (amount==oldbalanceOrg & newbalanceOrig==0 on 100% of fraud rows) |
| 9 | `fannie_mae_single_family_loans` (Fannie Mae SFL) | 12×12 | loan_portfolio_and_deposits | `application_date` vs `disbursement_date` temporal leakage | **BNK-FIND-05** observation-point audit (new) + OOT remediation; Round 7: **BNK-FIND-15** label-maturity warning (disbursement_date + orig_loan_term) |
| 10 | `freddie_mac_mortgage` (Freddie Mac SFL) | 12×13 | loan_portfolio_and_deposits | `next_payment_status` post-outcome column | BNK-GATE-01 blocker + ignore quarantine + FIND-01 suspicious; Round 7: **BNK-FIND-15** label-maturity warning (orig_date + orig_term) |
| 11 | `fico_heloc` (FICO xML Challenge) | 12×12 | credit_risk_and_default | -7/-8/-9 sentinel codes in trade features | **BNK-FIND-07** + RiskPerformance target detection; signature affinity |
| 12 | `bnp_paribas_cardif_claims` (Kaggle Cardif) | 12×11 | credit_risk_and_default | Currency-mixed `claim_amount` (€/$/£/¥/₹) | **BNK-FIND-06** mixed-currency audit (new) |
| 13 | `santander_customer_transaction` (Kaggle Santander) | 16×12 | transaction_fraud_and_aml | High-cardinality surrogate `ID_code` | what_to_ignore quarantine + sota entropy unique-key audit; signature affinity |
| 14 | `ifrs9_ecl_basel_enterprise_portfolio` (IFRS 9/Basel) | 12×12 | credit_risk_and_default | Impossible probability `pd_1yr`=1.5 | **BNK-FIND-07** PD/LGD bounds; Basel EL still computed |
| 15 | `aml_wire_structuring_surveillance` (SWIFT/FinCEN) | 12×10 | transaction_fraud_and_aml | Structuring band [$8k,$10k) ×3 | BNK-FIND-03 warning, "structuring band [$8k-$10k) hits=3" + Round-3 multi-day cluster ($29,740/CHASUS33) |
| 16 | `scorecard_monotonic_woe_binning` (Siddiqi/Moody's) | 20×8 | credit_risk_and_default | W-shaped WoE on `hard_inquiries_12m` (thin-file 0s & credit-hungry 6-9s both default) | **BNK-FIND-09** warning: strongly_non_monotone=[hard_inquiries_12m], constraint 0; util/income/fico keep ±1 constraints |
| 17 | `portfolio_psi_drift_monitoring` (Siddiqi/Freddie vintage) | 20×8 | credit_risk_and_default | `ext_source_2` collapses 0.55–0.80 → 0.02–0.12 in the last 6 cohorts | **BNK-FIND-08** warning: PSI=1.59 (≥0.25 band) on 70/30 chronological split; stable features stay <0.10 |
| 18 | `hmda_home_mortgage_disclosure` (FFIEC HMDA) | 12×12 | credit_risk_and_default | `applicant_sex` drives denials (female 1/6 vs male 5/6 approvals, AIR=0.20); race/age/zip proxies | **BNK-GATE-07** warning fail + AIR=0.20 four-fifths breach + adverse-action duty (CFPB 2022-03/2023-03) |
| 19 | `scorecard_pd_calibration_monitoring` (Basel PD monitoring) | 12×8 | credit_risk_and_default | `pd_model` ~3% vs 33% realized defaults; silent LGD=45%; undrawn ignored | **BNK-FIND-04**: Brier=0.304 MISCALIBRATED + decile reliability + LGD/CCF disclosure (EAD=drawn+0.75×undrawn) |
| 20 | `aml_multi_day_smurfing_wire_tape` (FinCEN/IRS IRM smurfing) | 12×9 | transaction_fraud_and_aml | 3× ~$4.2k wires in 5 days ($12,650) — zero rows in the single-row band | **BNK-FIND-03** multi-day aggregation fires with band hits=0; VDR 15.9% + alert-budget guidance |

Flaw types rotated: post-default leakage, post-outcome leakage, temporal leakage,
target coding, random-split vs GroupKFold (both repeated-entity and missing-entity variants),
extreme imbalance, surrogate IDs, sentinel codes, missingness, impossible probability,
currency mix, single-row structuring — plus Round-3 additions: non-monotone WoE,
distribution drift (PSI), protected-class proxies + disparate impact, PD miscalibration,
multi-day structuring — with clean controls policing false fires (German Credit full
suite; stable PSI companions inside fixtures 17/19).

Round 7 additions across the 20-dataset suite: `BNK-FIND-16` (model-tier hint) now rides
every banking run as a report-contract insight; `BNK-FIND-13` fires as a warning on the
hand-aligned toy extracts where one feature genuinely separates at KS=1.0 (amex `P_2`,
home-credit `AMT_CREDIT`, lending-club `int_rate`, fannie `orig_interest_rate`, HELOC
`ExternalRiskEstimate`, IFRS-9 `lgd_downturn`, AML `jurisdiction_risk_score`, scorecard
`monthly_income`/`bureau_score`) and **critical** on the PaySim fixture; the German
Credit clean control stays quiet (no near-perfect separation, no false positives).

## 2. Accuracy

| Metric | Result |
|---|---|
| Routing (orchestrator → banking, banking score strictly max) | **20/20 = 1.00** |
| Sub-domain detection | **20/20 = 1.00** |
| Flaw-detection recall (19 injected flaws flagged via gates/findings/ignore) | **19/19 = 1.00** |
| Specificity (clean German control: no blocker/warning gate false positives; GATE-07 passes-with-info on age; no PSI fire; FIND-09 stays insight) | **1/1 = 1.00** |

## 3. Harness bugs found & fixed (all in `services/banking_harness/**`, backward compatible)

1. **Target column proposed as split key** — `harness.py` BNK-GATE-06 treated any column with a
   `month`/`date` token as temporal, so Taiwan's *target* `default_payment_next_month` was offered
   as a GroupKFold/OOT key and masked the missing-entity problem. Targets are now excluded from
   entity/temporal split-key candidates.
2. **German 1=good/2=bad coding collapsed both classes to "bad"** — `_parse_binary_target` mapped
   1→1 and 2→1, producing a fake 100% event rate (false Gate-05 imbalance, corrupted WoE/IV/EL).
   Added `_detect_one_two_target_coding` and wired it into Gate 05, BNK-FIND-01 and BNK-FIND-04;
   German Credit now reports 33.33% and passes the imbalance gate.
3. **Dirty-number parser bugs** — European `12.500,00` parsed as 1,250,000 and `¥`/`₹`/`₩` symbols
   were dropped (inconsistent with the core profiler). `_parse_dirty_number` now applies
   last-separator-wins normalization and strips the full currency-symbol set.
4. **FICO HELOC target invisible** — `RiskPerformance` was never detected as the supervised target,
   disabling IV screening and imbalance gating. Added `riskperformance`/`risk_performance` tokens.
5. **Post-outcome columns escaped the leakage quarantine** — `next_payment_status`,
   `fraud_confirmed_after_review` and similar next-window/post-outcome fields were not in the
   leakage lexicon. Added precise tokens → blocker BNK-GATE-01 fires and `what_to_ignore` matches.
6. **Anonymized schemas routed to GENERAL** — Santander (`var_N` + `ID_code`) and HELOC
   (`MaxDelq*` + `ExternalRiskEstimate`) scored ~0 banking affinity. Added two narrow
   schema-signature rules in `detect_affinity` (0.9 each); runners-up score 0.0 / 0.24.
7. **Missing detectors** — no check existed for observation-point temporal leakage, mixed-currency
   amounts, or sentinel/impossible values. Added findings **BNK-FIND-05** (application vs
   disbursement), **BNK-FIND-06** (mixed currency), **BNK-FIND-07** (sentinels -7/-8/-9, 96/98
   counts, DAYS_EMPLOYED 365243, underage age, PD>1, extreme utilization).
8. **Field-guidance spec gaps** — `playbooks.py`: target spec now matches
   `class`/`loan_status`/`credit_risk`/`seriousdlqin2yrs`/`default_payment_next_month`/`sar_filed`/
   `structuring_alert`; bureau spec matches `credit_history`; surrogate spec matches `ID_code`;
   leakage ignore spec covers post-outcome tokens; credit-risk sub-domain keywords extended with
   `delq`/`riskperformance`.

### Round 3 (`banking-agent-r3`) — research-P1 implementations & self-bugs

9. **B1 — coarse IV screening** (research gap #6): BNK-FIND-01's 2-bin median split replaced by a
   5–10-bin quantile WoE engine (auto-capped to 3 bins under 5 events, min-population bin merging,
   explicit missing bin, Laplace smoothing) with PAVA monotone coarse-classing. New **BNK-FIND-09**
   emits the per-bin WoE table, reversal diagnostics, and a LightGBM/XGBoost `monotone_constraints`
   vector, firing (warning) on strongly non-monotone top features (W-shape rule: ≥2 direction
   reversals, ≥1.25 cumulative wrong-direction WoE movement).
10. **B2 — PSI was prose only** (gap #7): new **BNK-FIND-08** computes per-feature PSI on a 70/30
    chronological split (reference-quantile bins, 0.5 smoothing, ≥5-row actual-window guard) with
    0.10 investigate / 0.25 major-shift bands, OOT recalibration guidance, and the documented
    small-sample Type-I-error caveat (du Pisanie & Visagie 2023).
11. **B3 — zero fair-lending coverage** (gap #13/#14): new **BNK-GATE-07** detects ECOA/Reg B
    protected classes via token-only matching (no `trace_id`→`race` substring collisions), treats
    age/zip as permitted-but-restricted proxies (12 CFR 1002.12) that pass with guidance, fails
    (warning) on prohibited bases, computes the four-fifths adverse-impact ratio with structured
    evidence, and cites the adverse-action reason-code duty (12 CFR 1002.9(b)(2); CFPB Circulars
    2022-03 & 2023-03). Bonus true positive: the real UCI Taiwan schema (SEX/MARRIAGE) now fires
    with AIR=0.33.
12. **B4 — silent EL defaults** (gap #8/#9): BNK-FIND-04 now discloses every assumed PD/LGD
    parameter, computes Brier score + decile reliability when a PD column meets a binary target
    (MISCALIBRATED verdict + isotonic/Platt action, per Souza et al. and EBA GL 2017/16), and
    computes EAD = drawn + CCF 0.75 × `undrawn_commitment` per Basel IRB.
13. **B5 — single-row structuring only** (gap #16/#17): BNK-FIND-03 gains per-originator rolling
    7-day window aggregation flagging sums ≥$10,000 built from all-sub-threshold transactions
    (FinCEN: any amount, any days, any institutions) — dataset 15's CHASUS33 cluster ($29,740)
    plus a new smurfing fixture that the legacy band detector is provably blind to (hits=0) —
    plus dollar-weighted event share (VDR anchor) and alert-budget framing (85–95% FP, 2–4%
    actionable, top-K capture) in the finding text.
14. **Round-3 self-bug — temporal stem collisions**: short temporal tokens substring-matched
    ordinary features (`monthly_income` matched "month", `NumberOfTime30_59DaysPastDueNotWorse`
    matched "time"), hijacking the PSI split and firing drift on every feature. Temporal
    detection now splits long unambiguous tokens (substring-matched) from short stems
    (exact-token-only).
15. **Round-3 self-bug — non-monotone threshold too loose**: the initial ≥1-reversal rule fired
    on German Credit `duration_months` small-sample noise, breaking the clean control; tightened
    to the W-shape rule and deduplicated BNK-FIND-03 affected columns.
16. **Playbook/governance text** (`playbooks.py`): BNK-GATE-07 spec added; credit playbook gains
    the ECOA fair-lending invariant, workflow step, and AIR KPI; fraud playbook gains multi-day
    structuring + alert-budget invariants; SR 11-7 citations updated to **SR 26-2** (supersedes,
    April 2026); target lexicon extended (`application_denied`/`loan_denied`/`is_denied`); two
    competition insights added (CFPB fair lending; FinCEN/AML alert economics).

### Round 7 (`banking-agent-r7`) — P1.11 banking blind spots + section-3 fact-fixes

17. **B13 — PaySim-class label encoding invisible** (L07 F8/F18): new **BNK-FIND-13** fires
    *critical* when a fraud-like target coexists with PaySim-style `oldbalanceOrg/newbalanceOrig`
    (+dest) columns and `amount == oldbalanceOrg` / `newbalanceOrig == 0` on events but not
    non-events — message carries the reported AUC-PR 0.9997 → 0.386 single-ablation collapse
    (labeled UNVERIFIED as a general result) with drop-or-time-mask remediation. A generic
    `near_perfect_separation` trigger (same finding, warning) fires when any single feature
    separates events at exact KS ≥ 0.95 (≥3 events/non-events; entity-ID columns excluded) —
    "too good to be true — leakage review (Wynants BMJ 2020 basis)".
18. **B14 — accepted-only population unflagged** (L07 F15): new **BNK-FIND-14** detects a
    single-class accepted/approved application-outcome column beside a default target:
    "accepted-only sample: reject inference does NOT reliably fix this (Ehrhardt 2021; arXiv
    2606.18479) — report selection bias; through-the-door population differs". Mixed
    accepted/rejected populations are the negative control.
19. **B15 — label maturity** (L07 F20): new **BNK-FIND-15** fires on
    origination/disbursement-date + observation-window column pairs — defaults may not have
    matured for recent vintages; vintage analysis required.
20. **B16 — no model-tier/materiality notion** (L07 F10): new **BNK-FIND-16** `model_tier_hint`
    insight on every banking run — materiality (exposure/amount sums), complexity (feature /
    high-cardinality counts), uncertainty (event counts) — citing PRA SS1/23 principle 1 and
    SR 26-2 proportionality, explicitly framed as heuristics, never regulator-mandated
    thresholds (L07 F21).
21. **B17 — GMSC 96/98 sentinel pair** (L07 F14): BNK-FIND-07's delinquency-count sentinel
    rule now flags the named pair (96 AND 98 both present) on the wider `*_past_due` /
    delinquency-count family (not just `NumberOf*` spellings), while real day-measure columns
    (`days_past_due`/dpd) keep their legitimate 90+ values. BNK-FIND-11 cites its lane-F14
    basis (Yeh & Lien 2009 Taiwan / GMSC 2011 undocumented EDUCATION/MARRIAGE/PAY_* codes).
22. **B18 — PSI thresholds dressed as regulation** (L07 F5): the "standard Basel/SR 11-7 PSI
    thresholds" playbook claim is gone; BNK-FIND-08 labels the 0.10/0.25 bands conventional
    (Lewis 1994; Siddiqi "rules of thumb, not definitive") and reports n, bin count, and a
    chi-square-scaled homogeneity p-value per drifting feature via a pure-stdlib exact
    incomplete-gamma chi-square survival function.
23. **B19 — stale regulatory citations** (master-report section 3): CFPB Circulars 2022-03 &
    2023-03 are now cited as withdrawn 2025-05-12 with the 12 CFR 1002.9(b)(2) specific-reasons
    duty surviving (BNK-GATE-07 + playbooks); the four-fifths rule is relabeled an EEOC
    employment-law screening convention (UGESP) — not a lending legal threshold, Reg B effects
    test removed (rule effective 2026-07-21) — and BNK-GATE-07 now reports group **counts**
    alongside the AIR ratio plus a jurisdiction note (US-ECOA / US-FHA / state / EU), never
    ratio-only pass/fail; IV>0.5 is relabeled a community convention not in Siddiqi's bands —
    investigate for leakage, never auto-reject (BNK-FIND-01 wording fixed: "Basel scorecard IV
    bounds" attribution removed).

No `xfail` markers were needed — every expected detection is now enforced as a hard assertion.

## 4. Core change requests (out of my ownership; logged, not applied)

1. `libs/harness_core/profiler.py` — `_infer_semantic_tags` tags target-named columns containing
   `month`/`date` as *temporal* (hit Taiwan's target). A core guard ("never emit `temporal` for a
   column tagged `target`") would protect all 7 domains; banking compensates locally in Gate 06.
2. `services/orchestrator_service/orchestrator.py` — `OrchestrationRequest.metadata` only reaches
   the profile when `profile is None`; a pre-built profile + metadata silently drops
   population-level event rates that BNK-GATE-05 needs for extreme-imbalance detection.
3. `libs/harness_core/models.py` — `DomainFinding.severity` lacks an `info` level, forcing
   informational diagnostics into `insight` and flattening the prompt's severity spectrum.

## 5. Top remaining gaps

1. **Small-sample IV inflation** — the quantile WoE engine (like any fine binning) pushes
   clean-but-strong features past the 0.5 leakage-audit threshold on 8-20-row extracts, so
   BNK-FIND-01 stays critical on tiny samples where the old median split was milder; thresholds
   are sample-size-blind and need event-per-bin guards at production scale.
2. **Sample-dependent detection** — PSI/CSI, multi-day structuring, calibration, and sentinel
   screens all require `sample_rows`; schema-only profiles go un-screened, and 12-row extracts
   with 70/30 splits (actual window = 4 rows) are skipped by the >=5-row guard. Round 7 shipped
   the sample-size-aware PSI companion (bin counts + chi-square-scaled p per drifting feature),
   but the 0.10/0.25 bands themselves remain conventional triage, not a statistical test.
3. **Small-sample W-shape noise** — BNK-FIND-09 fires warning on some 12-row binning noise
   (BNP Cardif `debt_to_income`, HMDA `interest_rate`) that would likely coarse-class cleanly at
   full dataset size — treat as guidance and re-verify with production row counts.
4. **Fair lending is detection + AIR only** — standardized mean difference, BISG proxy
   construction, multivariate proxy testing, and the less-discriminatory-alternative search
   remain guidance text; AIR uses the first parseable protected attribute only.
5. **Pre-existing, unchanged** — 3-bucket sub-domain taxonomy (Santander behavioral / BNP
   claims still land in the nearest bucket) and BNK-GATE-03 decimal-vs-percent ambiguity when
   all rates sit in [0.5, 100].

## 6. SOTA recommendations

- Round 7 shipped the PSI sample-size companion (chi-square-scaled p + bin counts per drifting
  feature); the remaining ask is the IV>0.5 leakage threshold: event-per-bin / window-size
  guards so tiny extracts stop tripping leakage audits on clean features. The new
  near-perfect-separation KS screen (BNK-FIND-13, KS>=0.95 with >=3 events support) complements
  it with a drop-the-feature ablation trigger.
- Promote sentinel-code statistics and temporal-column typing into the core profiler so
  schema-only profiles can be screened for impossible values and OOT readiness; banking's
  long-token vs short-stem temporal split is the pattern to copy.
- Add a conditional-null leakage check `P(null | target=0)` vs `P(null | target=1)` per BNK-ANG-05.
- Compute SMD alongside AIR and extend the router/target lexicon for denial-style labels
  (`application_denied`) across domains once demographic or geographic fields appear.
