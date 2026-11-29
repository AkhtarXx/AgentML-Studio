"""Swarm SOTA benchmark suite for the Banking harness: 20 famous-industry datasets.

Domain agent: banking-agent (swarm mission "make the harness state of the art").
Round 3 (banking-agent-r3): +5 research-driven fixtures proving the P1 upgrades
(monotonic quantile WoE/IV, PSI drift, ECOA fair lending, PD calibration & EL
hygiene, multi-day structuring) fire on injected flaws and stay quiet on clean data.

Round 7 (banking-agent-r7, wave 2 P1.11): banking blind-spot findings per the
round-7 implementation plan + master-report section-3 fact-fixes:
BNK-FIND-13 PaySim-class balance-encoded label + near_perfect_separation warning,
BNK-FIND-14 accepted-only selection bias, BNK-FIND-15 label maturity,
BNK-FIND-16 model-tier hint (PRA SS1/23), GMSC 96/98 sentinel-pair extension on
BNK-FIND-07, lane-F14 citation on BNK-FIND-11, and PSI convention labeling with
bin counts + chi-square-scaled p on BNK-FIND-08.

Each dataset models a REAL famous source (Kaggle competition, UCI/Statlog benchmark,
GSE loan-level tape, or enterprise regulatory schema), injects a realistic data flaw
where applicable, and asserts the harness ACTUALLY detects it (blocker/warning gate
failures, `what_to_ignore` matched columns, or `real_data_findings`) — not just routing.

Datasets & injected flaws (rotated):
  1. amex_credit_default                  — repeated customer statements (random split vs GroupKFold)
  2. home_credit_default_risk             — >50% bureau missingness + DAYS_EMPLOYED=365243 sentinel
  3. ieee_cis_payment_fraud               — extreme class imbalance (3.5% fraud; PR-AUC required)
  4. lending_club_p2p                     — post-default leakage (recoveries, charge_off_date)
  5. give_me_some_credit                  — 96/98 sentinel counts, age 0, extreme utilization
  6. default_of_credit_card_clients_taiwan— no entity key (GroupKFold impossible)
  7. german_credit_statlog                — clean control (1=good / 2=bad target coding)
  8. ulb_credit_card_fraud_paysim_graph   — post-outcome column (fraud_confirmed_after_review)
  9. fannie_mae_single_family_loans       — temporal leakage (application vs disbursement date)
 10. freddie_mac_mortgage                 — post-outcome column (next_payment_status)
 11. fico_heloc                           — -7/-8/-9 sentinel codes (FICO xML challenge)
 12. bnp_paribas_cardif_claims            — currency-mixed claim amounts
 13. santander_customer_transaction       — high-cardinality surrogate ID (ID_code)
 14. ifrs9_ecl_basel_enterprise_portfolio — impossible probability (pd_1yr = 1.5)
 15. aml_wire_structuring_surveillance    — AML structuring band [$8k, $10k)
 16. scorecard_monotonic_woe_binning      — strongly non-monotone U-shaped WoE (hard_inquiries_12m)
 17. portfolio_psi_drift_monitoring       — ext_source_2 shifts hard in the last 30% time window
 18. hmda_home_mortgage_disclosure        — applicant_sex/zip_code proxies + disparate denials (AIR=0.20)
 19. scorecard_pd_calibration_monitoring — pd_model ~4% vs 33% realized defaults (miscalibrated)
 20. aml_multi_day_smurfing_wire_tape     — 3x ~$4.2k wires in 5 days (multi-day structuring, no band rows)

Sub-domains exercised: credit_risk_and_default (10), transaction_fraud_and_aml (6),
loan_portfolio_and_deposits (2) — plus clean specificity controls (German Credit;
the PD-calibration fixture also carries monotone features and stable PSI windows).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.banking_harness.harness import BankingHarness
from services.banking_harness.playbooks import SUB_DOMAINS as BANKING_SUB_DOMAINS
from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest


# ---------------------------------------------------------------------------
# Dataset definitions (8-20 rows, 8-14 columns each, realistic schemas)
# ---------------------------------------------------------------------------


def _ieee_cis_rows() -> list[dict[str, Any]]:
    """20 IEEE-CIS style card transactions with a 3.5% fraud-rate sample (1 fraud / 20)."""
    amounts = [
        49.99, 75.00, 32.50, 120.00, 59.99, 88.75, 240.00, 45.20, 19.99, 64.10,
        31.80, 99.00, 55.40, 77.30, 28.90, 41.60, 84.20, 37.75, 92.15, 1240.75,
    ]
    products = ["W", "W", "C", "W", "H", "W", "C", "W", "R", "W", "W", "H", "C", "W", "W", "R", "W", "C", "W", "H"]
    cards = [13926, 13926, 4500, 13926, 2755, 13926, 4500, 4500, 13926, 2755,
             13926, 4500, 2755, 13926, 13926, 4500, 2755, 13926, 4500, 13926]
    rows: list[dict[str, Any]] = []
    dt = 86400
    for i in range(20):
        dt += 65 * (i + 1)
        rows.append(
            {
                "TransactionID": 3000000 + i,
                "TransactionDT": dt,
                "TransactionAmt": amounts[i],
                "ProductCD": products[i],
                "card1": cards[i],
                "card2": 320 + (i % 4),
                "addr1": 315 if cards[i] == 13926 else 204,
                "dist1": 23.0 + i,
                "C1": float(1 + (i % 5)),
                "D1": float(14 if i % 3 else 30),
                "isFraud": 1 if i == 19 else 0,
            }
        )
    return rows


def _santander_rows() -> list[dict[str, Any]]:
    """16 Santander-style rows: ID_code surrogate, target, anonymized var_0..var_9."""
    var_0 = [3, 0, 5, 14, 2, 7, 1, 9, 4, 6, 11, 8, 2, 13, 0, 5]
    var_1 = [8.63, -3.21, 11.74, 4.31, -6.11, 9.22, 2.48, -1.90, 7.56, -4.33, 12.83, 5.92, -2.76, 10.48, 3.65, -5.22]
    var_2 = [1.178, 0.695, -0.394, 2.015, 1.410, -0.691, 0.521, -1.241, 0.088, 1.834, -0.988, 0.252, 1.649, -0.450, 0.749, -1.510]
    var_3 = [12.16, 8.44, 15.83, 3.71, 10.09, 6.55, 13.28, 9.91, 4.37, 11.64, 7.82, 14.55, 5.19, 16.01, 8.28, 12.73]
    var_4 = [0.42, 1.86, 0.72, 2.19, 0.15, 1.37, 0.95, 0.28, 1.64, 2.42, 0.54, 1.11, 0.87, 1.99, 0.32, 1.52]
    var_5 = [-2.71, 3.46, -5.83, 6.29, -1.17, 4.85, -3.94, 2.08, -6.42, 5.77, -0.63, 3.31, -4.28, 1.92, -2.55, 4.66]
    var_6 = [45.61, 38.29, 52.87, 61.44, 29.08, 47.53, 55.19, 40.72, 63.98, 34.26, 49.81, 57.35, 42.64, 31.87, 59.52, 46.18]
    var_7 = [0.024, 0.147, 0.313, 0.078, 0.225, 0.189, 0.046, 0.268, 0.102, 0.155, 0.283, 0.071, 0.198, 0.334, 0.123, 0.256]
    var_8 = [156.32, 201.75, 98.64, 254.18, 133.07, 187.49, 112.85, 176.92, 143.26, 219.63, 165.48, 231.94, 128.71, 198.36, 154.09, 210.57]
    var_9 = [10.75, 6.28, 13.42, 8.91, 4.63, 11.98, 15.07, 7.36, 9.24, 12.63, 5.81, 14.19, 8.07, 16.88, 3.76, 10.31]
    rows: list[dict[str, Any]] = []
    for i in range(16):
        rows.append(
            {
                "ID_code": f"train_{i}",
                "target": 1 if i in (3, 11) else 0,
                "var_0": var_0[i],
                "var_1": var_1[i],
                "var_2": var_2[i],
                "var_3": var_3[i],
                "var_4": var_4[i],
                "var_5": var_5[i],
                "var_6": var_6[i],
                "var_7": var_7[i],
                "var_8": var_8[i],
                "var_9": var_9[i],
            }
        )
    return rows


BANKING_SWARM_DATASETS: list[dict[str, Any]] = [
    # 1) Kaggle American Express Default Prediction (longitudinal monthly statements)
    {
        "name": "amex_credit_default",
        "modeled_after": "Kaggle American Express Default Prediction",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "repeated customer statements: random K-Fold would split the same customer across train/test",
        "expected_detection": "BNK-GATE-06 must mandate GroupKFold on customer_ID and detect the longitudinal panel",
        "metadata": {},
        "rows": [
            {"customer_ID": "AMX_C01", "S_2": "2018-03-31", "P_2": 0.88, "D_39": 0.01, "B_1": 0.14, "S_3": 0.12, "B_4": 0.22, "D_75": 0.05, "target": 0},
            {"customer_ID": "AMX_C01", "S_2": "2018-04-30", "P_2": 0.86, "D_39": 0.02, "B_1": 0.19, "S_3": 0.14, "B_4": 0.25, "D_75": 0.06, "target": 0},
            {"customer_ID": "AMX_C01", "S_2": "2018-05-31", "P_2": 0.87, "D_39": 0.01, "B_1": 0.17, "S_3": 0.13, "B_4": 0.24, "D_75": 0.05, "target": 0},
            {"customer_ID": "AMX_C02", "S_2": "2018-03-31", "P_2": 0.72, "D_39": 0.05, "B_1": 0.31, "S_3": 0.22, "B_4": 0.33, "D_75": 0.11, "target": 0},
            {"customer_ID": "AMX_C02", "S_2": "2018-04-30", "P_2": 0.70, "D_39": 0.06, "B_1": 0.29, "S_3": 0.24, "B_4": 0.35, "D_75": 0.12, "target": 0},
            {"customer_ID": "AMX_C02", "S_2": "2018-05-31", "P_2": 0.73, "D_39": 0.05, "B_1": 0.30, "S_3": 0.23, "B_4": 0.34, "D_75": 0.11, "target": 0},
            {"customer_ID": "AMX_C03", "S_2": "2018-03-31", "P_2": 0.21, "D_39": 0.92, "B_1": 0.95, "S_3": 0.68, "B_4": 0.88, "D_75": 0.70, "target": 1},
            {"customer_ID": "AMX_C03", "S_2": "2018-04-30", "P_2": 0.18, "D_39": 0.94, "B_1": 0.96, "S_3": 0.72, "B_4": 0.90, "D_75": 0.75, "target": 1},
            {"customer_ID": "AMX_C03", "S_2": "2018-05-31", "P_2": 0.15, "D_39": 0.95, "B_1": 0.97, "S_3": 0.75, "B_4": 0.93, "D_75": 0.80, "target": 1},
            {"customer_ID": "AMX_C04", "S_2": "2018-03-31", "P_2": 0.55, "D_39": 0.40, "B_1": 0.60, "S_3": 0.40, "B_4": 0.50, "D_75": 0.30, "target": 1},
            {"customer_ID": "AMX_C04", "S_2": "2018-04-30", "P_2": 0.41, "D_39": 0.60, "B_1": 0.75, "S_3": 0.50, "B_4": 0.66, "D_75": 0.50, "target": 1},
            {"customer_ID": "AMX_C04", "S_2": "2018-05-31", "P_2": 0.33, "D_39": 0.80, "B_1": 0.88, "S_3": 0.60, "B_4": 0.80, "D_75": 0.65, "target": 1},
        ],
    },
    # 2) Kaggle Home Credit Default Risk (application_train)
    {
        "name": "home_credit_default_risk",
        "modeled_after": "Kaggle Home Credit Default Risk",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "EXT_SOURCE_1 bureau score 58% missing (thin-file) + DAYS_EMPLOYED=365243 pensioner sentinel",
        "expected_detection": "BNK-GATE-04 fails on EXT_SOURCE_1; BNK-FIND-07 flags the DAYS_EMPLOYED sentinel",
        "metadata": {},
        "rows": [
            {"SK_ID_CURR": 100001, "AMT_CREDIT": 450000.0, "AMT_ANNUITY": 45000.0, "AMT_INCOME_TOTAL": 90000.0, "AMT_GOODS_PRICE": 430000.0, "EXT_SOURCE_1": 0.21, "EXT_SOURCE_2": 0.34, "DAYS_BIRTH": -12000, "DAYS_EMPLOYED": -1500, "NAME_CONTRACT_TYPE": "cash_loans", "TARGET": 1},
            {"SK_ID_CURR": 100002, "AMT_CREDIT": 220000.0, "AMT_ANNUITY": 15000.0, "AMT_INCOME_TOTAL": 110000.0, "AMT_GOODS_PRICE": 210000.0, "EXT_SOURCE_1": 0.76, "EXT_SOURCE_2": 0.71, "DAYS_BIRTH": -16000, "DAYS_EMPLOYED": -4500, "NAME_CONTRACT_TYPE": "cash_loans", "TARGET": 0},
            {"SK_ID_CURR": 100003, "AMT_CREDIT": 310000.0, "AMT_ANNUITY": 18000.0, "AMT_INCOME_TOTAL": 105000.0, "AMT_GOODS_PRICE": 300000.0, "EXT_SOURCE_1": None, "EXT_SOURCE_2": 0.80, "DAYS_BIRTH": -14200, "DAYS_EMPLOYED": -3200, "NAME_CONTRACT_TYPE": "cash_loans", "TARGET": 0},
            {"SK_ID_CURR": 100004, "AMT_CREDIT": 520000.0, "AMT_ANNUITY": 52000.0, "AMT_INCOME_TOTAL": 95000.0, "AMT_GOODS_PRICE": 505000.0, "EXT_SOURCE_1": 0.14, "EXT_SOURCE_2": 0.19, "DAYS_BIRTH": -11100, "DAYS_EMPLOYED": -800, "NAME_CONTRACT_TYPE": "cash_loans", "TARGET": 1},
            {"SK_ID_CURR": 100005, "AMT_CREDIT": 150000.0, "AMT_ANNUITY": 9000.0, "AMT_INCOME_TOTAL": 68000.0, "AMT_GOODS_PRICE": 140000.0, "EXT_SOURCE_1": None, "EXT_SOURCE_2": 0.62, "DAYS_BIRTH": -18500, "DAYS_EMPLOYED": 365243, "NAME_CONTRACT_TYPE": "cash_loans", "TARGET": 0},
            {"SK_ID_CURR": 100006, "AMT_CREDIT": 350000.0, "AMT_ANNUITY": 21000.0, "AMT_INCOME_TOTAL": 50000.0, "AMT_GOODS_PRICE": 340000.0, "EXT_SOURCE_1": None, "EXT_SOURCE_2": 0.29, "DAYS_BIRTH": -13500, "DAYS_EMPLOYED": -2100, "NAME_CONTRACT_TYPE": "revolving_loans", "TARGET": 0},
            {"SK_ID_CURR": 100007, "AMT_CREDIT": 280000.0, "AMT_ANNUITY": 26000.0, "AMT_INCOME_TOTAL": 49000.0, "AMT_GOODS_PRICE": 270000.0, "EXT_SOURCE_1": 0.52, "EXT_SOURCE_2": 0.45, "DAYS_BIRTH": -12800, "DAYS_EMPLOYED": -1900, "NAME_CONTRACT_TYPE": "cash_loans", "TARGET": 0},
            {"SK_ID_CURR": 100008, "AMT_CREDIT": 190000.0, "AMT_ANNUITY": 12000.0, "AMT_INCOME_TOTAL": 92000.0, "AMT_GOODS_PRICE": 185000.0, "EXT_SOURCE_1": None, "EXT_SOURCE_2": 0.75, "DAYS_BIRTH": -17200, "DAYS_EMPLOYED": -8200, "NAME_CONTRACT_TYPE": "cash_loans", "TARGET": 0},
            {"SK_ID_CURR": 100009, "AMT_CREDIT": 410000.0, "AMT_ANNUITY": 38000.0, "AMT_INCOME_TOTAL": 84000.0, "AMT_GOODS_PRICE": 400000.0, "EXT_SOURCE_1": None, "EXT_SOURCE_2": 0.23, "DAYS_BIRTH": -11900, "DAYS_EMPLOYED": -1300, "NAME_CONTRACT_TYPE": "cash_loans", "TARGET": 1},
            {"SK_ID_CURR": 100010, "AMT_CREDIT": 260000.0, "AMT_ANNUITY": 16500.0, "AMT_INCOME_TOTAL": 76000.0, "AMT_GOODS_PRICE": 250000.0, "EXT_SOURCE_1": None, "EXT_SOURCE_2": 0.88, "DAYS_BIRTH": -15300, "DAYS_EMPLOYED": -5100, "NAME_CONTRACT_TYPE": "cash_loans", "TARGET": 0},
            {"SK_ID_CURR": 100011, "AMT_CREDIT": 330000.0, "AMT_ANNUITY": 24000.0, "AMT_INCOME_TOTAL": 46000.0, "AMT_GOODS_PRICE": 320000.0, "EXT_SOURCE_1": None, "EXT_SOURCE_2": 0.38, "DAYS_BIRTH": -12600, "DAYS_EMPLOYED": -2400, "NAME_CONTRACT_TYPE": "revolving_loans", "TARGET": 0},
            {"SK_ID_CURR": 100012, "AMT_CREDIT": 175000.0, "AMT_ANNUITY": 10500.0, "AMT_INCOME_TOTAL": 88000.0, "AMT_GOODS_PRICE": 168000.0, "EXT_SOURCE_1": 0.66, "EXT_SOURCE_2": 0.79, "DAYS_BIRTH": -19800, "DAYS_EMPLOYED": -9500, "NAME_CONTRACT_TYPE": "cash_loans", "TARGET": 0},
        ],
    },
    # 3) Kaggle IEEE-CIS Payment Fraud (Vesta card-not-present transactions)
    {
        "name": "ieee_cis_payment_fraud",
        "modeled_after": "Kaggle IEEE-CIS Fraud Detection",
        "expected_sub_domain": "transaction_fraud_and_aml",
        "flaw_injected": "extreme class imbalance (population fraud_rate=3.5%); ROC-AUC/accuracy would mislead",
        "expected_detection": "BNK-GATE-05 must fail and direct to PR-AUC / top-K capture metrics, not ROC-AUC",
        "metadata": {"fraud_rate": 0.035},
        "rows": _ieee_cis_rows(),
    },
    # 4) LendingClub P2P accepted loans
    {
        "name": "lending_club_p2p",
        "modeled_after": "LendingClub Loan Data (accepted loans 2007-2018)",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "post-default leakage columns: recoveries + charge_off_date populated only after charge-off",
        "expected_detection": "BNK-GATE-01 blocker fails; both columns in what_to_ignore; BNK-FIND-01 critical IV leakage",
        "metadata": {},
        "rows": [
            {"loan_amnt": 15000.0, "term": "36_months", "int_rate": 7.35, "installment": 465.0, "grade": "A", "annual_inc": 92000.0, "dti": 12.4, "fico_range_low": 760, "recoveries": 0.0, "charge_off_date": None, "loan_status": 0},
            {"loan_amnt": 22000.0, "term": "60_months", "int_rate": 11.8, "installment": 486.0, "grade": "B", "annual_inc": 74000.0, "dti": 18.2, "fico_range_low": 710, "recoveries": 0.0, "charge_off_date": None, "loan_status": 0},
            {"loan_amnt": 9600.0, "term": "36_months", "int_rate": 9.6, "installment": 308.0, "grade": "B", "annual_inc": 58000.0, "dti": 22.1, "fico_range_low": 695, "recoveries": 0.0, "charge_off_date": None, "loan_status": 0},
            {"loan_amnt": 35000.0, "term": "60_months", "int_rate": 14.2, "installment": 818.0, "grade": "C", "annual_inc": 61000.0, "dti": 27.6, "fico_range_low": 670, "recoveries": 0.0, "charge_off_date": None, "loan_status": 0},
            {"loan_amnt": 12000.0, "term": "36_months", "int_rate": 10.9, "installment": 392.0, "grade": "B", "annual_inc": 88000.0, "dti": 15.8, "fico_range_low": 725, "recoveries": 0.0, "charge_off_date": None, "loan_status": 0},
            {"loan_amnt": 18000.0, "term": "36_months", "int_rate": 12.4, "installment": 601.0, "grade": "C", "annual_inc": 66000.0, "dti": 24.9, "fico_range_low": 655, "recoveries": 0.0, "charge_off_date": None, "loan_status": 0},
            {"loan_amnt": 28000.0, "term": "60_months", "int_rate": 22.9, "installment": 980.0, "grade": "E", "annual_inc": 42000.0, "dti": 44.5, "fico_range_low": 620, "recoveries": 1450.0, "charge_off_date": "2025-03-10", "loan_status": 1},
            {"loan_amnt": 24000.0, "term": "60_months", "int_rate": 19.4, "installment": 860.0, "grade": "D", "annual_inc": 48000.0, "dti": 41.8, "fico_range_low": 635, "recoveries": 900.0, "charge_off_date": "2025-01-22", "loan_status": 1},
            {"loan_amnt": 8000.0, "term": "36_months", "int_rate": 17.7, "installment": 289.0, "grade": "D", "annual_inc": 31000.0, "dti": 38.4, "fico_range_low": 610, "recoveries": 320.0, "charge_off_date": "2025-02-14", "loan_status": 1},
            {"loan_amnt": 15000.0, "term": "36_months", "int_rate": 21.5, "installment": 503.0, "grade": "E", "annual_inc": 36000.0, "dti": 43.2, "fico_range_low": 615, "recoveries": 1180.0, "charge_off_date": "2025-04-05", "loan_status": 1},
            {"loan_amnt": 31000.0, "term": "60_months", "int_rate": 24.9, "installment": 1120.0, "grade": "F", "annual_inc": 39000.0, "dti": 47.6, "fico_range_low": 605, "recoveries": 2500.0, "charge_off_date": "2025-05-19", "loan_status": 1},
            {"loan_amnt": 6000.0, "term": "36_months", "int_rate": 18.9, "installment": 215.0, "grade": "D", "annual_inc": 28000.0, "dti": 39.1, "fico_range_low": 628, "recoveries": 640.0, "charge_off_date": "2025-06-30", "loan_status": 1},
        ],
    },
    # 5) Kaggle Give Me Some Credit (SeriousDlqin2yrs)
    {
        "name": "give_me_some_credit",
        "modeled_after": "Kaggle Give Me Some Credit",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "famous 96/98 delinquency-count sentinels, age=0, RUOUL=3210 extreme utilization",
        "expected_detection": "BNK-FIND-07 must flag sentinel counts, impossible age, and extreme utilization",
        "metadata": {},
        "rows": [
            {"RevolvingUtilizationOfUnsecuredLines": 0.94, "age": 38, "NumberOfTime30_59DaysPastDueNotWorse": 2, "DebtRatio": 0.52, "MonthlyIncome": 4200.0, "NumberOfOpenCreditLinesAndLoans": 4, "NumberOfTimes90DaysLate": 1, "NumberRealEstateLoansOrLines": 1, "NumberOfDependents": 2, "SeriousDlqin2yrs": 1},
            {"RevolvingUtilizationOfUnsecuredLines": 0.15, "age": 52, "NumberOfTime30_59DaysPastDueNotWorse": 0, "DebtRatio": 0.24, "MonthlyIncome": 8500.0, "NumberOfOpenCreditLinesAndLoans": 8, "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 0, "NumberOfDependents": 0, "SeriousDlqin2yrs": 0},
            {"RevolvingUtilizationOfUnsecuredLines": 3210.0, "age": 0, "NumberOfTime30_59DaysPastDueNotWorse": 98, "DebtRatio": 0.48, "MonthlyIncome": None, "NumberOfOpenCreditLinesAndLoans": 2, "NumberOfTimes90DaysLate": 96, "NumberRealEstateLoansOrLines": 2, "NumberOfDependents": 1, "SeriousDlqin2yrs": 0},
            {"RevolvingUtilizationOfUnsecuredLines": 0.89, "age": 41, "NumberOfTime30_59DaysPastDueNotWorse": 3, "DebtRatio": 0.48, "MonthlyIncome": 3800.0, "NumberOfOpenCreditLinesAndLoans": 6, "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 1, "NumberOfDependents": 3, "SeriousDlqin2yrs": 1},
            {"RevolvingUtilizationOfUnsecuredLines": 0.22, "age": 60, "NumberOfTime30_59DaysPastDueNotWorse": 0, "DebtRatio": 0.19, "MonthlyIncome": 9100.0, "NumberOfOpenCreditLinesAndLoans": 3, "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 3, "NumberOfDependents": 0, "SeriousDlqin2yrs": 0},
            {"RevolvingUtilizationOfUnsecuredLines": 0.78, "age": 45, "NumberOfTime30_59DaysPastDueNotWorse": 1, "DebtRatio": 0.35, "MonthlyIncome": None, "NumberOfOpenCreditLinesAndLoans": 9, "NumberOfTimes90DaysLate": 2, "NumberRealEstateLoansOrLines": 0, "NumberOfDependents": 2, "SeriousDlqin2yrs": 0},
            {"RevolvingUtilizationOfUnsecuredLines": 0.31, "age": 33, "NumberOfTime30_59DaysPastDueNotWorse": 0, "DebtRatio": 0.28, "MonthlyIncome": 6300.0, "NumberOfOpenCreditLinesAndLoans": 5, "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 1, "NumberOfDependents": 1, "SeriousDlqin2yrs": 0},
            {"RevolvingUtilizationOfUnsecuredLines": 0.65, "age": 57, "NumberOfTime30_59DaysPastDueNotWorse": 0, "DebtRatio": 0.61, "MonthlyIncome": None, "NumberOfOpenCreditLinesAndLoans": 7, "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 2, "NumberOfDependents": 1, "SeriousDlqin2yrs": 0},
            {"RevolvingUtilizationOfUnsecuredLines": 0.05, "age": 29, "NumberOfTime30_59DaysPastDueNotWorse": 0, "DebtRatio": 0.15, "MonthlyIncome": 7200.0, "NumberOfOpenCreditLinesAndLoans": 4, "NumberOfTimes90DaysLate": 1, "NumberRealEstateLoansOrLines": 0, "NumberOfDependents": 0, "SeriousDlqin2yrs": 0},
            {"RevolvingUtilizationOfUnsecuredLines": 0.52, "age": 48, "NumberOfTime30_59DaysPastDueNotWorse": 0, "DebtRatio": 0.39, "MonthlyIncome": 5400.0, "NumberOfOpenCreditLinesAndLoans": 11, "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 1, "NumberOfDependents": 4, "SeriousDlqin2yrs": 1},
            {"RevolvingUtilizationOfUnsecuredLines": 0.44, "age": 36, "NumberOfTime30_59DaysPastDueNotWorse": 0, "DebtRatio": 0.55, "MonthlyIncome": 4600.0, "NumberOfOpenCreditLinesAndLoans": 2, "NumberOfTimes90DaysLate": 3, "NumberRealEstateLoansOrLines": 4, "NumberOfDependents": 2, "SeriousDlqin2yrs": 0},
            {"RevolvingUtilizationOfUnsecuredLines": 0.97, "age": 62, "NumberOfTime30_59DaysPastDueNotWorse": 0, "DebtRatio": 0.27, "MonthlyIncome": 8100.0, "NumberOfOpenCreditLinesAndLoans": 6, "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 0, "NumberOfDependents": 1, "SeriousDlqin2yrs": 0},
        ],
    },
    # 6) UCI default of credit card clients (Taiwan, 2005)
    {
        "name": "default_of_credit_card_clients_taiwan",
        "modeled_after": "UCI Default of Credit Card Clients (Taiwan 2005)",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "no customer/entity key: GroupKFold and per-customer paneling impossible",
        "expected_detection": "BNK-GATE-06 must fail with the missing-entity guidance mentioning GroupKFold",
        "metadata": {},
        "rows": [
            {"LIMIT_BAL": 50000.0, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 24, "PAY_0": 2, "PAY_2": 2, "BILL_AMT1": 47500.0, "BILL_AMT2": 46000.0, "PAY_AMT1": 1000.0, "PAY_AMT2": 1200.0, "default_payment_next_month": 1},
            {"LIMIT_BAL": 200000.0, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 2, "AGE": 34, "PAY_0": -1, "PAY_2": -1, "BILL_AMT1": 24000.0, "BILL_AMT2": 22000.0, "PAY_AMT1": 5000.0, "PAY_AMT2": 4800.0, "default_payment_next_month": 0},
            {"LIMIT_BAL": 80000.0, "SEX": 1, "EDUCATION": 0, "MARRIAGE": 0, "AGE": 45, "PAY_0": 0, "PAY_2": 0, "BILL_AMT1": 76000.0, "BILL_AMT2": 74000.0, "PAY_AMT1": 0.0, "PAY_AMT2": 500.0, "default_payment_next_month": 1},
            {"LIMIT_BAL": 150000.0, "SEX": 2, "EDUCATION": 3, "MARRIAGE": 1, "AGE": 28, "PAY_0": -1, "PAY_2": -1, "BILL_AMT1": 12000.0, "BILL_AMT2": 10000.0, "PAY_AMT1": 12000.0, "PAY_AMT2": 11000.0, "default_payment_next_month": 0},
            {"LIMIT_BAL": 210000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 51, "PAY_0": -2, "PAY_2": -2, "BILL_AMT1": 3500.0, "BILL_AMT2": 3100.0, "PAY_AMT1": 2600.0, "PAY_AMT2": 2400.0, "default_payment_next_month": 0},
            {"LIMIT_BAL": 60000.0, "SEX": 1, "EDUCATION": 0, "MARRIAGE": 2, "AGE": 37, "PAY_0": 2, "PAY_2": 2, "BILL_AMT1": 39200.0, "BILL_AMT2": 38100.0, "PAY_AMT1": 800.0, "PAY_AMT2": 750.0, "default_payment_next_month": 1},
            {"LIMIT_BAL": 120000.0, "SEX": 1, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 29, "PAY_0": 0, "PAY_2": 0, "BILL_AMT1": 21000.0, "BILL_AMT2": 19500.0, "PAY_AMT1": 2100.0, "PAY_AMT2": 2000.0, "default_payment_next_month": 0},
            {"LIMIT_BAL": 90000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 0, "AGE": 41, "PAY_0": -1, "PAY_2": -1, "BILL_AMT1": 6600.0, "BILL_AMT2": 5900.0, "PAY_AMT1": 5400.0, "PAY_AMT2": 5000.0, "default_payment_next_month": 0},
            {"LIMIT_BAL": 180000.0, "SEX": 2, "EDUCATION": 4, "MARRIAGE": 2, "AGE": 55, "PAY_0": 1, "PAY_2": 0, "BILL_AMT1": 88000.0, "BILL_AMT2": 85000.0, "PAY_AMT1": 3300.0, "PAY_AMT2": 3100.0, "default_payment_next_month": 0},
            {"LIMIT_BAL": 100000.0, "SEX": 1, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 31, "PAY_0": -2, "PAY_2": -2, "BILL_AMT1": 13500.0, "BILL_AMT2": 12800.0, "PAY_AMT1": 1500.0, "PAY_AMT2": 1400.0, "default_payment_next_month": 1},
            {"LIMIT_BAL": 300000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 47, "PAY_0": 3, "PAY_2": 2, "BILL_AMT1": 6800.0, "BILL_AMT2": 6100.0, "PAY_AMT1": 8900.0, "PAY_AMT2": 9100.0, "default_payment_next_month": 0},
            {"LIMIT_BAL": 70000.0, "SEX": 1, "EDUCATION": 0, "MARRIAGE": 1, "AGE": 38, "PAY_0": 0, "PAY_2": 0, "BILL_AMT1": 42300.0, "BILL_AMT2": 40100.0, "PAY_AMT1": 1200.0, "PAY_AMT2": 1000.0, "default_payment_next_month": 0},
        ],
    },
    # 7) UCI Statlog German Credit Data
    {
        "name": "german_credit_statlog",
        "modeled_after": "UCI Statlog German Credit Data (1000 rows, 20 attributes)",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "none (clean specificity control); target `class` coded 1=good / 2=bad",
        "expected_detection": "clean gates must pass; 1/2 target coding must be decoded (event rate 33.33%, not 100%)",
        "metadata": {},
        "rows": [
            {"checking_status": "<0", "duration_months": 24, "credit_history": "critical", "purpose": "new_car", "credit_amount": 4500.0, "savings_status": "<100", "employment": ">=7", "installment_rate": 4, "age": 23, "housing": "own", "existing_credits": 1, "class": 2},
            {"checking_status": "0<=X<200", "duration_months": 12, "credit_history": "existing_paid", "purpose": "furniture", "credit_amount": 1800.0, "savings_status": ">=1000", "employment": "1<=X<4", "installment_rate": 2, "age": 45, "housing": "rent", "existing_credits": 2, "class": 1},
            {"checking_status": ">=200", "duration_months": 36, "credit_history": "delayed", "purpose": "used_car", "credit_amount": 8200.0, "savings_status": "<100", "employment": "4<=X<7", "installment_rate": 4, "age": 34, "housing": "own", "existing_credits": 1, "class": 1},
            {"checking_status": "no_checking", "duration_months": 18, "credit_history": "existing_paid", "purpose": "radio_tv", "credit_amount": 2500.0, "savings_status": "500<=X<1000", "employment": "unemployed", "installment_rate": 2, "age": 52, "housing": "free", "existing_credits": 1, "class": 1},
            {"checking_status": "<0", "duration_months": 9, "credit_history": "critical", "purpose": "education", "credit_amount": 1100.0, "savings_status": ">=1000", "employment": "1<=X<4", "installment_rate": 3, "age": 41, "housing": "own", "existing_credits": 2, "class": 2},
            {"checking_status": ">=200", "duration_months": 30, "credit_history": "existing_paid", "purpose": "new_car", "credit_amount": 6800.0, "savings_status": "<100", "employment": ">=7", "installment_rate": 4, "age": 29, "housing": "rent", "existing_credits": 1, "class": 1},
            {"checking_status": "0<=X<200", "duration_months": 15, "credit_history": "no_credits", "purpose": "repairs", "credit_amount": 3200.0, "savings_status": "500<=X<1000", "employment": "<1", "installment_rate": 2, "age": 38, "housing": "own", "existing_credits": 3, "class": 1},
            {"checking_status": "<0", "duration_months": 42, "credit_history": "delayed", "purpose": "used_car", "credit_amount": 12500.0, "savings_status": "<100", "employment": "4<=X<7", "installment_rate": 4, "age": 27, "housing": "free", "existing_credits": 2, "class": 1},
            {"checking_status": "no_checking", "duration_months": 12, "credit_history": "existing_paid", "purpose": "business", "credit_amount": 1900.0, "savings_status": ">=1000", "employment": "1<=X<4", "installment_rate": 1, "age": 61, "housing": "own", "existing_credits": 1, "class": 1},
            {"checking_status": ">=200", "duration_months": 21, "credit_history": "critical", "purpose": "furniture", "credit_amount": 5600.0, "savings_status": "<100", "employment": ">=7", "installment_rate": 3, "age": 35, "housing": "rent", "existing_credits": 1, "class": 2},
            {"checking_status": "0<=X<200", "duration_months": 27, "credit_history": "delayed", "purpose": "radio_tv", "credit_amount": 7400.0, "savings_status": "100<=X<500", "employment": "<1", "installment_rate": 4, "age": 48, "housing": "own", "existing_credits": 2, "class": 2},
            {"checking_status": "<0", "duration_months": 48, "credit_history": "all_paid", "purpose": "education", "credit_amount": 9900.0, "savings_status": "no_savings", "employment": "unemployed", "installment_rate": 4, "age": 33, "housing": "free", "existing_credits": 1, "class": 1},
        ],
    },
    # 8) ULB credit card fraud rendered as a PaySim-style mobile money transaction graph
    {
        "name": "ulb_credit_card_fraud_paysim_graph",
        "modeled_after": "ULB credit card fraud / PaySim mobile money transaction graph",
        "expected_sub_domain": "transaction_fraud_and_aml",
        "flaw_injected": "post-outcome column fraud_confirmed_after_review (= isFraud, only known after investigation)",
        "expected_detection": "BNK-GATE-01 blocker fails; column quarantined in what_to_ignore; BNK-FIND-01 IV leakage",
        "metadata": {},
        "rows": [
            {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1231006815", "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0, "nameDest": "C1666544295", "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "isFraud": 1, "fraud_confirmed_after_review": 1},
            {"step": 1, "type": "TRANSFER", "amount": 420000.0, "nameOrig": "C840083671", "oldbalanceOrg": 420000.0, "newbalanceOrig": 0.0, "nameDest": "C38997010", "oldbalanceDest": 21182.0, "newbalanceDest": 441182.0, "isFraud": 1, "fraud_confirmed_after_review": 1},
            {"step": 2, "type": "PAYMENT", "amount": 7839.64, "nameOrig": "C1231006815", "oldbalanceOrg": 170136.0, "newbalanceOrig": 160296.36, "nameDest": "M1979787155", "oldbalanceDest": 0.0, "newbalanceDest": 7839.64, "isFraud": 0, "fraud_confirmed_after_review": 0},
            {"step": 2, "type": "PAYMENT", "amount": 1864.28, "nameOrig": "C1666544295", "oldbalanceOrg": 21249.0, "newbalanceOrig": 19384.72, "nameDest": "M2044282225", "oldbalanceDest": 0.0, "newbalanceDest": 1864.28, "isFraud": 0, "fraud_confirmed_after_review": 0},
            {"step": 3, "type": "PAYMENT", "amount": 700.50, "nameOrig": "C214080841", "oldbalanceOrg": 4290.0, "newbalanceOrig": 3589.50, "nameDest": "M172501031", "oldbalanceDest": 0.0, "newbalanceDest": 700.50, "isFraud": 0, "fraud_confirmed_after_review": 0},
            {"step": 4, "type": "CASH_OUT", "amount": 4150.00, "nameOrig": "C190112721", "oldbalanceOrg": 4150.0, "newbalanceOrig": 0.0, "nameDest": "C553315112", "oldbalanceDest": 0.0, "newbalanceDest": 4150.0, "isFraud": 0, "fraud_confirmed_after_review": 0},
            {"step": 5, "type": "PAYMENT", "amount": 250.00, "nameOrig": "C214080841", "oldbalanceOrg": 3339.50, "newbalanceOrig": 3089.50, "nameDest": "M323358829", "oldbalanceDest": 0.0, "newbalanceDest": 250.0, "isFraud": 0, "fraud_confirmed_after_review": 0},
            {"step": 6, "type": "DEBIT", "amount": 6200.75, "nameOrig": "C137951041", "oldbalanceOrg": 6200.75, "newbalanceOrig": 0.0, "nameDest": "M194365276", "oldbalanceDest": 0.0, "newbalanceDest": 6200.75, "isFraud": 0, "fraud_confirmed_after_review": 0},
            {"step": 7, "type": "PAYMENT", "amount": 990.20, "nameOrig": "C840083671", "oldbalanceOrg": 15650.20, "newbalanceOrig": 14660.00, "nameDest": "M852596321", "oldbalanceDest": 0.0, "newbalanceDest": 990.20, "isFraud": 0, "fraud_confirmed_after_review": 0},
            {"step": 8, "type": "CASH_OUT", "amount": 3350.40, "nameOrig": "C190112721", "oldbalanceOrg": 3350.40, "newbalanceOrig": 0.0, "nameDest": "C809045119", "oldbalanceDest": 510.0, "newbalanceDest": 3860.40, "isFraud": 0, "fraud_confirmed_after_review": 0},
            {"step": 9, "type": "PAYMENT", "amount": 480.99, "nameOrig": "C137951041", "oldbalanceOrg": 4108.13, "newbalanceOrig": 3627.14, "nameDest": "M980366511", "oldbalanceDest": 0.0, "newbalanceDest": 480.99, "isFraud": 0, "fraud_confirmed_after_review": 0},
            {"step": 10, "type": "PAYMENT", "amount": 1580.00, "nameOrig": "C553315112", "oldbalanceOrg": 5730.40, "newbalanceOrig": 4150.40, "nameDest": "M159712414", "oldbalanceDest": 0.0, "newbalanceDest": 1580.00, "isFraud": 0, "fraud_confirmed_after_review": 0},
        ],
    },
    # 9) Fannie Mae Single-Family Loan Acquisition + Performance sample
    {
        "name": "fannie_mae_single_family_loans",
        "modeled_after": "Fannie Mae Single-Family Loan Performance Data",
        "expected_sub_domain": "loan_portfolio_and_deposits",
        "flaw_injected": "temporal leakage: disbursement_date recorded after application_date (post-observation-point field)",
        "expected_detection": "BNK-FIND-05 must flag application vs disbursement observation-point leakage",
        "metadata": {},
        "rows": [
            {"loan_id": "FMA-0001", "origination_channel": "Retail", "seller_name": "JPMORGAN CHASE", "application_date": "2017-01-05", "disbursement_date": "2017-02-04", "orig_upb": 320000.0, "orig_interest_rate": 4.25, "orig_loan_term": 360, "ltv_pct": 80.0, "fico_orig": 742, "dti": 36.0, "is_default": 0},
            {"loan_id": "FMA-0002", "origination_channel": "Correspondent", "seller_name": "WELLS FARGO", "application_date": "2017-01-11", "disbursement_date": "2017-02-08", "orig_upb": 210000.0, "orig_interest_rate": 3.75, "orig_loan_term": 360, "ltv_pct": 70.0, "fico_orig": 770, "dti": 24.0, "is_default": 0},
            {"loan_id": "FMA-0003", "origination_channel": "Broker", "seller_name": "QUICKEN LOANS", "application_date": "2017-01-19", "disbursement_date": "2017-02-15", "orig_upb": 450000.0, "orig_interest_rate": 7.85, "orig_loan_term": 360, "ltv_pct": 95.0, "fico_orig": 622, "dti": 48.0, "is_default": 1},
            {"loan_id": "FMA-0004", "origination_channel": "Retail", "seller_name": "BANK OF AMERICA", "application_date": "2017-02-02", "disbursement_date": "2017-03-01", "orig_upb": 180000.0, "orig_interest_rate": 3.25, "orig_loan_term": 360, "ltv_pct": 60.0, "fico_orig": 781, "dti": 19.0, "is_default": 0},
            {"loan_id": "FMA-0005", "origination_channel": "Correspondent", "seller_name": "US BANK", "application_date": "2017-02-14", "disbursement_date": "2017-03-12", "orig_upb": 275000.0, "orig_interest_rate": 5.60, "orig_loan_term": 360, "ltv_pct": 88.0, "fico_orig": 648, "dti": 42.0, "is_default": 1},
            {"loan_id": "FMA-0006", "origination_channel": "Broker", "seller_name": "JPMORGAN CHASE", "application_date": "2017-03-03", "disbursement_date": "2017-04-01", "orig_upb": 240000.0, "orig_interest_rate": 4.15, "orig_loan_term": 360, "ltv_pct": 75.0, "fico_orig": 728, "dti": 31.0, "is_default": 0},
            {"loan_id": "FMA-0007", "origination_channel": "Retail", "seller_name": "CITIZENS BANK", "application_date": "2017-03-15", "disbursement_date": "2017-04-14", "orig_upb": 410000.0, "orig_interest_rate": 6.75, "orig_loan_term": 360, "ltv_pct": 92.0, "fico_orig": 631, "dti": 46.0, "is_default": 1},
            {"loan_id": "FMA-0008", "origination_channel": "Correspondent", "seller_name": "PNC BANK", "application_date": "2017-04-06", "disbursement_date": "2017-05-04", "orig_upb": 195000.0, "orig_interest_rate": 3.90, "orig_loan_term": 360, "ltv_pct": 68.0, "fico_orig": 765, "dti": 22.0, "is_default": 0},
            {"loan_id": "FMA-0009", "origination_channel": "Broker", "seller_name": "WELLS FARGO", "application_date": "2017-04-22", "disbursement_date": "2017-05-21", "orig_upb": 360000.0, "orig_interest_rate": 5.15, "orig_loan_term": 360, "ltv_pct": 85.0, "fico_orig": 655, "dti": 39.0, "is_default": 0},
            {"loan_id": "FMA-0010", "origination_channel": "Retail", "seller_name": "BANK OF AMERICA", "application_date": "2017-05-09", "disbursement_date": "2017-06-07", "orig_upb": 155000.0, "orig_interest_rate": 3.45, "orig_loan_term": 360, "ltv_pct": 62.0, "fico_orig": 788, "dti": 17.0, "is_default": 0},
            {"loan_id": "FMA-0011", "origination_channel": "Correspondent", "seller_name": "US BANK", "application_date": "2017-05-25", "disbursement_date": "2017-06-23", "orig_upb": 430000.0, "orig_interest_rate": 7.10, "orig_loan_term": 360, "ltv_pct": 94.0, "fico_orig": 618, "dti": 47.0, "is_default": 1},
            {"loan_id": "FMA-0012", "origination_channel": "Broker", "seller_name": "QUICKEN LOANS", "application_date": "2017-06-12", "disbursement_date": "2017-07-11", "orig_upb": 295000.0, "orig_interest_rate": 4.65, "orig_loan_term": 360, "ltv_pct": 78.0, "fico_orig": 705, "dti": 33.0, "is_default": 0},
        ],
    },
    # 10) Freddie Mac Single-Family Monthly Loan-Level Performance
    {
        "name": "freddie_mac_mortgage",
        "modeled_after": "Freddie Mac Single-Family Loan-Level Dataset (monthly performance)",
        "expected_sub_domain": "loan_portfolio_and_deposits",
        "flaw_injected": "post-outcome column next_payment_status (next window's delinquency state)",
        "expected_detection": "BNK-GATE-01 blocker fails on next_payment_status; quarantined in what_to_ignore",
        "metadata": {},
        "rows": [
            {"loan_id": "FMC-1001", "orig_date": "2016-03-01", "first_payment_date": "2016-04-01", "orig_upb": 305000.0, "orig_rate": 4.50, "orig_term": 360, "cltv": 80.0, "fico_orig": 735, "monthly_reporting_period": "2025-01-31", "curr_upb": 281400.0, "loan_age": 106, "next_payment_status": "current", "zero_bal_code": 0},
            {"loan_id": "FMC-1002", "orig_date": "2015-07-15", "first_payment_date": "2015-09-01", "orig_upb": 212000.0, "orig_rate": 3.875, "orig_term": 360, "cltv": 72.0, "fico_orig": 772, "monthly_reporting_period": "2025-01-31", "curr_upb": 176350.0, "loan_age": 113, "next_payment_status": "current", "zero_bal_code": 0},
            {"loan_id": "FMC-1003", "orig_date": "2018-11-01", "first_payment_date": "2018-12-01", "orig_upb": 398000.0, "orig_rate": 7.25, "orig_term": 360, "cltv": 95.0, "fico_orig": 626, "monthly_reporting_period": "2025-01-31", "curr_upb": 383900.0, "loan_age": 74, "next_payment_status": "90_dpd", "zero_bal_code": 0},
            {"loan_id": "FMC-1004", "orig_date": "2017-01-20", "first_payment_date": "2017-03-01", "orig_upb": 173000.0, "orig_rate": 3.625, "orig_term": 360, "cltv": 65.0, "fico_orig": 784, "monthly_reporting_period": "2025-01-31", "curr_upb": 141200.0, "loan_age": 95, "next_payment_status": "current", "zero_bal_code": 0},
            {"loan_id": "FMC-1005", "orig_date": "2019-05-01", "first_payment_date": "2019-06-01", "orig_upb": 265000.0, "orig_rate": 5.875, "orig_term": 360, "cltv": 87.0, "fico_orig": 651, "monthly_reporting_period": "2025-01-31", "curr_upb": 250700.0, "loan_age": 68, "next_payment_status": "60_dpd", "zero_bal_code": 0},
            {"loan_id": "FMC-1006", "orig_date": "2014-09-10", "first_payment_date": "2014-10-01", "orig_upb": 248000.0, "orig_rate": 4.125, "orig_term": 360, "cltv": 78.0, "fico_orig": 744, "monthly_reporting_period": "2025-01-31", "curr_upb": 168900.0, "loan_age": 123, "next_payment_status": "current", "zero_bal_code": 1},
            {"loan_id": "FMC-1007", "orig_date": "2020-02-01", "first_payment_date": "2020-03-01", "orig_upb": 331000.0, "orig_rate": 6.50, "orig_term": 360, "cltv": 90.0, "fico_orig": 638, "monthly_reporting_period": "2025-01-31", "curr_upb": 321500.0, "loan_age": 59, "next_payment_status": "30_dpd", "zero_bal_code": 0},
            {"loan_id": "FMC-1008", "orig_date": "2016-10-01", "first_payment_date": "2016-11-01", "orig_upb": 154000.0, "orig_rate": 3.99, "orig_term": 360, "cltv": 70.0, "fico_orig": 769, "monthly_reporting_period": "2025-01-31", "curr_upb": 117800.0, "loan_age": 98, "next_payment_status": "current", "zero_bal_code": 0},
            {"loan_id": "FMC-1009", "orig_date": "2021-08-01", "first_payment_date": "2021-09-01", "orig_upb": 445000.0, "orig_rate": 7.75, "orig_term": 360, "cltv": 96.0, "fico_orig": 615, "monthly_reporting_period": "2025-01-31", "curr_upb": 438600.0, "loan_age": 40, "next_payment_status": "90_dpd", "zero_bal_code": 0},
            {"loan_id": "FMC-1010", "orig_date": "2018-04-15", "first_payment_date": "2018-06-01", "orig_upb": 199000.0, "orig_rate": 4.375, "orig_term": 360, "cltv": 75.0, "fico_orig": 751, "monthly_reporting_period": "2025-01-31", "curr_upb": 167300.0, "loan_age": 79, "next_payment_status": "current", "zero_bal_code": 0},
            {"loan_id": "FMC-1011", "orig_date": "2013-06-01", "first_payment_date": "2013-07-01", "orig_upb": 362000.0, "orig_rate": 3.375, "orig_term": 360, "cltv": 68.0, "fico_orig": 791, "monthly_reporting_period": "2025-01-31", "curr_upb": 223400.0, "loan_age": 138, "next_payment_status": "current", "zero_bal_code": 1},
            {"loan_id": "FMC-1012", "orig_date": "2019-12-01", "first_payment_date": "2020-01-01", "orig_upb": 289000.0, "orig_rate": 6.125, "orig_term": 360, "cltv": 89.0, "fico_orig": 642, "monthly_reporting_period": "2025-01-31", "curr_upb": 276200.0, "loan_age": 60, "next_payment_status": "30_dpd", "zero_bal_code": 0},
        ],
    },
    # 11) FICO HELOC (xML Challenge)
    {
        "name": "fico_heloc",
        "modeled_after": "FICO HELOC Home Equity Line of Credit (xML Challenge)",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "FICO HELOC sentinel codes: -9 (no record), -8 (invalid), -7 (not found) in trade features",
        "expected_detection": "BNK-FIND-07 must flag sentinel-coded columns; RiskPerformance treated as target",
        "metadata": {},
        "rows": [
            {"RiskPerformance": "Bad", "ExternalRiskEstimate": 52, "MSinceOldestTradeLine": 144, "MSinceMostRecentTradeOpen": 12, "AverageMInFile": 108, "NumSatisfactoryTrades": 14, "NumTotalTrades": 22, "NumTradesOpeninLast12M": 3, "MaxDelq2PublicRecLast12M": 5, "MaxDelqEver": 7, "NetFractionInstallBurden": 61, "NumInstallTrades": 6},
            {"RiskPerformance": "Good", "ExternalRiskEstimate": 78, "MSinceOldestTradeLine": 256, "MSinceMostRecentTradeOpen": 4, "AverageMInFile": 187, "NumSatisfactoryTrades": 26, "NumTotalTrades": 34, "NumTradesOpeninLast12M": 1, "MaxDelq2PublicRecLast12M": 0, "MaxDelqEver": 2, "NetFractionInstallBurden": 22, "NumInstallTrades": 3},
            {"RiskPerformance": "Bad", "ExternalRiskEstimate": -9, "MSinceOldestTradeLine": 88, "MSinceMostRecentTradeOpen": 9, "AverageMInFile": 72, "NumSatisfactoryTrades": 9, "NumTotalTrades": 16, "NumTradesOpeninLast12M": 2, "MaxDelq2PublicRecLast12M": 6, "MaxDelqEver": 8, "NetFractionInstallBurden": 74, "NumInstallTrades": 8},
            {"RiskPerformance": "Good", "ExternalRiskEstimate": 84, "MSinceOldestTradeLine": 301, "MSinceMostRecentTradeOpen": 2, "AverageMInFile": 224, "NumSatisfactoryTrades": 31, "NumTotalTrades": 39, "NumTradesOpeninLast12M": 0, "MaxDelq2PublicRecLast12M": 0, "MaxDelqEver": 0, "NetFractionInstallBurden": 12, "NumInstallTrades": 2},
            {"RiskPerformance": "Bad", "ExternalRiskEstimate": 45, "MSinceOldestTradeLine": 63, "MSinceMostRecentTradeOpen": 18, "AverageMInFile": 57, "NumSatisfactoryTrades": 7, "NumTotalTrades": 13, "NumTradesOpeninLast12M": 4, "MaxDelq2PublicRecLast12M": 7, "MaxDelqEver": 9, "NetFractionInstallBurden": 88, "NumInstallTrades": 9},
            {"RiskPerformance": "Good", "ExternalRiskEstimate": 71, "MSinceOldestTradeLine": -8, "MSinceMostRecentTradeOpen": 6, "AverageMInFile": 96, "NumSatisfactoryTrades": 18, "NumTotalTrades": 25, "NumTradesOpeninLast12M": 1, "MaxDelq2PublicRecLast12M": 2, "MaxDelqEver": 3, "NetFractionInstallBurden": 35, "NumInstallTrades": 4},
            {"RiskPerformance": "Good", "ExternalRiskEstimate": 76, "MSinceOldestTradeLine": 212, "MSinceMostRecentTradeOpen": 3, "AverageMInFile": 154, "NumSatisfactoryTrades": 24, "NumTotalTrades": 31, "NumTradesOpeninLast12M": 0, "MaxDelq2PublicRecLast12M": 0, "MaxDelqEver": 1, "NetFractionInstallBurden": 18, "NumInstallTrades": 3},
            {"RiskPerformance": "Bad", "ExternalRiskEstimate": 58, "MSinceOldestTradeLine": 120, "MSinceMostRecentTradeOpen": 21, "AverageMInFile": 91, "NumSatisfactoryTrades": 11, "NumTotalTrades": 19, "NumTradesOpeninLast12M": 5, "MaxDelq2PublicRecLast12M": -9, "MaxDelqEver": 6, "NetFractionInstallBurden": 69, "NumInstallTrades": 7},
            {"RiskPerformance": "Good", "ExternalRiskEstimate": 81, "MSinceOldestTradeLine": 178, "MSinceMostRecentTradeOpen": 8, "AverageMInFile": 132, "NumSatisfactoryTrades": 21, "NumTotalTrades": 28, "NumTradesOpeninLast12M": 2, "MaxDelq2PublicRecLast12M": 1, "MaxDelqEver": 2, "NetFractionInstallBurden": 28, "NumInstallTrades": 3},
            {"RiskPerformance": "Bad", "ExternalRiskEstimate": 49, "MSinceOldestTradeLine": 75, "MSinceMostRecentTradeOpen": 15, "AverageMInFile": 68, "NumSatisfactoryTrades": 6, "NumTotalTrades": 11, "NumTradesOpeninLast12M": 3, "MaxDelq2PublicRecLast12M": 4, "MaxDelqEver": 5, "NetFractionInstallBurden": -7, "NumInstallTrades": 5},
            {"RiskPerformance": "Good", "ExternalRiskEstimate": 73, "MSinceOldestTradeLine": 240, "MSinceMostRecentTradeOpen": 5, "AverageMInFile": 176, "NumSatisfactoryTrades": 23, "NumTotalTrades": 30, "NumTradesOpeninLast12M": 1, "MaxDelq2PublicRecLast12M": 0, "MaxDelqEver": 0, "NetFractionInstallBurden": 25, "NumInstallTrades": 4},
            {"RiskPerformance": "Good", "ExternalRiskEstimate": 87, "MSinceOldestTradeLine": 322, "MSinceMostRecentTradeOpen": 1, "AverageMInFile": 258, "NumSatisfactoryTrades": 34, "NumTotalTrades": 41, "NumTradesOpeninLast12M": 0, "MaxDelq2PublicRecLast12M": 0, "MaxDelqEver": 0, "NetFractionInstallBurden": 9, "NumInstallTrades": 1},
        ],
    },
    # 12) Kaggle BNP Paribas Cardif Claims Management
    {
        "name": "bnp_paribas_cardif_claims",
        "modeled_after": "Kaggle BNP Paribas Cardif Claims Management (credit-protection insurance claims)",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "currency-mixed claim_amount strings (EUR/USD/GBP/JPY/INR) without FX normalization",
        "expected_detection": "BNK-FIND-06 must flag mixed currency denominations on claim_amount",
        "metadata": {},
        "rows": [
            {"claim_id": "CLM-0001", "client_id": "CLI-0001", "coverage_type": "credit_life", "claim_incident_date": "2025-02-11", "claim_amount": "€12,500.00", "premium_amount": 42.0, "outstanding_credit_balance": 12500.0, "debt_to_income": 0.34, "bureau_score": 631, "days_past_due_at_claim": 0, "claim_class": 1},
            {"claim_id": "CLM-0002", "client_id": "CLI-0002", "coverage_type": "unemployment", "claim_incident_date": "2025-02-18", "claim_amount": "$19,800.00", "premium_amount": 55.0, "outstanding_credit_balance": 19800.0, "debt_to_income": 0.41, "bureau_score": 619, "days_past_due_at_claim": 44, "claim_class": 1},
            {"claim_id": "CLM-0003", "client_id": "CLI-0003", "coverage_type": "involuntary_unemployment", "claim_incident_date": "2025-02-25", "claim_amount": "£4,200.00", "premium_amount": 31.0, "outstanding_credit_balance": 5300.0, "debt_to_income": 0.28, "bureau_score": 688, "days_past_due_at_claim": 11, "claim_class": 0},
            {"claim_id": "CLM-0004", "client_id": "CLI-0004", "coverage_type": "credit_disability", "claim_incident_date": "2025-03-04", "claim_amount": "¥1,450,000", "premium_amount": 67.0, "outstanding_credit_balance": 9700.0, "debt_to_income": 0.36, "bureau_score": 654, "days_past_due_at_claim": 22, "claim_class": 1},
            {"claim_id": "CLM-0005", "client_id": "CLI-0005", "coverage_type": "credit_life", "claim_incident_date": "2025-03-12", "claim_amount": "₹850,000.00", "premium_amount": 39.0, "outstanding_credit_balance": 10200.0, "debt_to_income": 0.30, "bureau_score": 672, "days_past_due_at_claim": 0, "claim_class": 0},
            {"claim_id": "CLM-0006", "client_id": "CLI-0006", "coverage_type": "unemployment", "claim_incident_date": "2025-03-19", "claim_amount": "7,600.00", "premium_amount": 28.0, "outstanding_credit_balance": 7600.0, "debt_to_income": 0.24, "bureau_score": 701, "days_past_due_at_claim": 33, "claim_class": 0},
            {"claim_id": "CLM-0007", "client_id": "CLI-0007", "coverage_type": "credit_disability", "claim_incident_date": "2025-03-27", "claim_amount": "€3,150.00", "premium_amount": 24.0, "outstanding_credit_balance": 3900.0, "debt_to_income": 0.19, "bureau_score": 729, "days_past_due_at_claim": 0, "claim_class": 0},
            {"claim_id": "CLM-0008", "client_id": "CLI-0008", "coverage_type": "credit_life", "claim_incident_date": "2025-04-02", "claim_amount": "$1,940.00", "premium_amount": 18.0, "outstanding_credit_balance": 2400.0, "debt_to_income": 0.15, "bureau_score": 745, "days_past_due_at_claim": 0, "claim_class": 0},
            {"claim_id": "CLM-0009", "client_id": "CLI-0009", "coverage_type": "involuntary_unemployment", "claim_incident_date": "2025-04-09", "claim_amount": "£980.00", "premium_amount": 12.0, "outstanding_credit_balance": 1200.0, "debt_to_income": 0.11, "bureau_score": 762, "days_past_due_at_claim": 0, "claim_class": 0},
            {"claim_id": "CLM-0010", "client_id": "CLI-0010", "coverage_type": "unemployment", "claim_incident_date": "2025-04-15", "claim_amount": "$5,400.00", "premium_amount": 36.0, "outstanding_credit_balance": 5400.0, "debt_to_income": 0.26, "bureau_score": 696, "days_past_due_at_claim": 55, "claim_class": 1},
            {"claim_id": "CLM-0011", "client_id": "CLI-0011", "coverage_type": "credit_disability", "claim_incident_date": "2025-04-22", "claim_amount": "€21,000.00", "premium_amount": 74.0, "outstanding_credit_balance": 21000.0, "debt_to_income": 0.45, "bureau_score": 604, "days_past_due_at_claim": 18, "claim_class": 1},
            {"claim_id": "CLM-0012", "client_id": "CLI-0012", "coverage_type": "credit_life", "claim_incident_date": "2025-04-30", "claim_amount": "$2,300.00", "premium_amount": 21.0, "outstanding_credit_balance": 2900.0, "debt_to_income": 0.17, "bureau_score": 738, "days_past_due_at_claim": 0, "claim_class": 0},
        ],
    },
    # 13) Kaggle Santander Customer Transaction Prediction
    {
        "name": "santander_customer_transaction",
        "modeled_after": "Kaggle Santander Customer Transaction Prediction (anonymized var_* features)",
        "expected_sub_domain": "transaction_fraud_and_aml",
        "flaw_injected": "high-cardinality surrogate key ID_code unique per row (row-memorization trap)",
        "expected_detection": "ID_code quarantined in what_to_ignore + unique-key entropy audit finding",
        "metadata": {},
        "rows": _santander_rows(),
    },
    # 14) IFRS 9 ECL enterprise portfolio (Basel III / IFRS 9 provisioning)
    {
        "name": "ifrs9_ecl_basel_enterprise_portfolio",
        "modeled_after": "IFRS 9 ECL provisioning tape (Basel III enterprise wholesale portfolio)",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "impossible probability: pd_1yr = 1.5 (150%) mixed with decimal probabilities",
        "expected_detection": "BNK-FIND-07 must flag pd_1yr out-of-bounds; Basel EL still computed on EAD",
        "metadata": {},
        "rows": [
            {"obligor_id": "OBL-001", "sector": "retail_trade", "internal_rating": "BBB", "pd_1yr": 0.002, "lgd_downturn": 0.35, "ead_drawn": 12000000.0, "undrawn_commitment": 8000000.0, "rwa": 3600000.0, "npl_default_flag": 0, "ifrs9_stage": 1, "reporting_date": "2025-06-30", "country": "DEU"},
            {"obligor_id": "OBL-002", "sector": "manufacturing", "internal_rating": "BB-", "pd_1yr": 0.035, "lgd_downturn": 0.45, "ead_drawn": 5000000.0, "undrawn_commitment": 1000000.0, "rwa": 4200000.0, "npl_default_flag": 0, "ifrs9_stage": 2, "reporting_date": "2025-06-30", "country": "FRA"},
            {"obligor_id": "OBL-003", "sector": "construction", "internal_rating": "B+", "pd_1yr": 0.08, "lgd_downturn": 0.52, "ead_drawn": 3200000.0, "undrawn_commitment": 500000.0, "rwa": 2900000.0, "npl_default_flag": 0, "ifrs9_stage": 2, "reporting_date": "2025-06-30", "country": "ESP"},
            {"obligor_id": "OBL-004", "sector": "healthcare", "internal_rating": "A+", "pd_1yr": 0.012, "lgd_downturn": 0.38, "ead_drawn": 8000000.0, "undrawn_commitment": 4000000.0, "rwa": 4800000.0, "npl_default_flag": 0, "ifrs9_stage": 1, "reporting_date": "2025-06-30", "country": "NLD"},
            {"obligor_id": "OBL-005", "sector": "shipping", "internal_rating": "CCC", "pd_1yr": 1.5, "lgd_downturn": 0.60, "ead_drawn": 3500000.0, "undrawn_commitment": 200000.0, "rwa": 5100000.0, "npl_default_flag": 1, "ifrs9_stage": 3, "reporting_date": "2025-06-30", "country": "GRC"},
            {"obligor_id": "OBL-006", "sector": "hospitality", "internal_rating": "CCC+", "pd_1yr": 0.22, "lgd_downturn": 0.58, "ead_drawn": 1800000.0, "undrawn_commitment": 150000.0, "rwa": 2700000.0, "npl_default_flag": 1, "ifrs9_stage": 3, "reporting_date": "2025-06-30", "country": "ITA"},
            {"obligor_id": "OBL-007", "sector": "utilities", "internal_rating": "AA-", "pd_1yr": 0.005, "lgd_downturn": 0.30, "ead_drawn": 15000000.0, "undrawn_commitment": 6000000.0, "rwa": 3900000.0, "npl_default_flag": 0, "ifrs9_stage": 1, "reporting_date": "2025-06-30", "country": "DEU"},
            {"obligor_id": "OBL-008", "sector": "automotive", "internal_rating": "BB", "pd_1yr": 0.045, "lgd_downturn": 0.44, "ead_drawn": 6700000.0, "undrawn_commitment": 2200000.0, "rwa": 4400000.0, "npl_default_flag": 0, "ifrs9_stage": 2, "reporting_date": "2025-06-30", "country": "FRA"},
            {"obligor_id": "OBL-009", "sector": "real_estate", "internal_rating": "B", "pd_1yr": 0.09, "lgd_downturn": 0.55, "ead_drawn": 2400000.0, "undrawn_commitment": 300000.0, "rwa": 2200000.0, "npl_default_flag": 1, "ifrs9_stage": 3, "reporting_date": "2025-06-30", "country": "ESP"},
            {"obligor_id": "OBL-010", "sector": "technology", "internal_rating": "A", "pd_1yr": 0.018, "lgd_downturn": 0.40, "ead_drawn": 9200000.0, "undrawn_commitment": 3100000.0, "rwa": 4600000.0, "npl_default_flag": 0, "ifrs9_stage": 1, "reporting_date": "2025-06-30", "country": "IRL"},
            {"obligor_id": "OBL-011", "sector": "transport", "internal_rating": "B+", "pd_1yr": 0.11, "lgd_downturn": 0.50, "ead_drawn": 1400000.0, "undrawn_commitment": 100000.0, "rwa": 1500000.0, "npl_default_flag": 0, "ifrs9_stage": 2, "reporting_date": "2025-06-30", "country": "PRT"},
            {"obligor_id": "OBL-012", "sector": "chemicals", "internal_rating": "BBB+", "pd_1yr": 0.003, "lgd_downturn": 0.36, "ead_drawn": 10500000.0, "undrawn_commitment": 4500000.0, "rwa": 4000000.0, "npl_default_flag": 0, "ifrs9_stage": 1, "reporting_date": "2025-06-30", "country": "BEL"},
        ],
    },
    # 15) SWIFT wire AML structuring surveillance
    {
        "name": "aml_wire_structuring_surveillance",
        "modeled_after": "SWIFT MT-103 wire surveillance / FinCEN CTR structuring typologies",
        "expected_sub_domain": "transaction_fraud_and_aml",
        "flaw_injected": "AML structuring: three wires clustered in the [$8,000, $10,000) band below the CTR threshold",
        "expected_detection": "BNK-FIND-03 must report structuring band hits and elevate to warning severity",
        "metadata": {},
        "rows": [
            {"wire_id": "W-900001", "txn_date": "2025-03-03", "remitter_bic": "CHASUS33", "beneficiary_bic": "VPBKVGSX", "correspondent_country": "VGB", "jurisdiction_risk_score": 0.92, "wire_amount_usd": 9850.0, "pep_flag": 1, "sar_filed": 1, "structuring_alert": 1},
            {"wire_id": "W-900002", "txn_date": "2025-03-04", "remitter_bic": "CHASUS33", "beneficiary_bic": "VPBKVGSX", "correspondent_country": "VGB", "jurisdiction_risk_score": 0.93, "wire_amount_usd": 9900.0, "pep_flag": 1, "sar_filed": 1, "structuring_alert": 1},
            {"wire_id": "W-900003", "txn_date": "2025-03-05", "remitter_bic": "CHASUS33", "beneficiary_bic": "VPBKVGSX", "correspondent_country": "VGB", "jurisdiction_risk_score": 0.95, "wire_amount_usd": 9990.0, "pep_flag": 1, "sar_filed": 1, "structuring_alert": 1},
            {"wire_id": "W-900004", "txn_date": "2025-03-06", "remitter_bic": "CITIUS33", "beneficiary_bic": "DEUTDEFF", "correspondent_country": "DEU", "jurisdiction_risk_score": 0.12, "wire_amount_usd": 25000.0, "pep_flag": 0, "sar_filed": 0, "structuring_alert": 0},
            {"wire_id": "W-900005", "txn_date": "2025-03-07", "remitter_bic": "BOFAUS3N", "beneficiary_bic": "BARCGB22", "correspondent_country": "GBR", "jurisdiction_risk_score": 0.15, "wire_amount_usd": 42000.0, "pep_flag": 0, "sar_filed": 0, "structuring_alert": 0},
            {"wire_id": "W-900006", "txn_date": "2025-03-10", "remitter_bic": "BNPAFRPP", "beneficiary_bic": "BNPANL2A", "correspondent_country": "NLD", "jurisdiction_risk_score": 0.18, "wire_amount_usd": 120000.0, "pep_flag": 0, "sar_filed": 0, "structuring_alert": 0},
            {"wire_id": "W-900007", "txn_date": "2025-03-11", "remitter_bic": "MHCBCATT", "beneficiary_bic": "MHCBCATT", "correspondent_country": "CAN", "jurisdiction_risk_score": 0.10, "wire_amount_usd": 3500.0, "pep_flag": 0, "sar_filed": 0, "structuring_alert": 0},
            {"wire_id": "W-900008", "txn_date": "2025-03-12", "remitter_bic": "UBSWCHZH", "beneficiary_bic": "UBSWCHZH", "correspondent_country": "CHE", "jurisdiction_risk_score": 0.14, "wire_amount_usd": 480000.0, "pep_flag": 0, "sar_filed": 0, "structuring_alert": 0},
            {"wire_id": "W-900009", "txn_date": "2025-03-13", "remitter_bic": "COBADEFF", "beneficiary_bic": "ABNANL2A", "correspondent_country": "NLD", "jurisdiction_risk_score": 0.16, "wire_amount_usd": 15000.0, "pep_flag": 0, "sar_filed": 0, "structuring_alert": 0},
            {"wire_id": "W-900010", "txn_date": "2025-03-17", "remitter_bic": "HSBCGB2L", "beneficiary_bic": "HSBCHKHH", "correspondent_country": "HKG", "jurisdiction_risk_score": 0.41, "wire_amount_usd": 68000.0, "pep_flag": 0, "sar_filed": 0, "structuring_alert": 0},
            {"wire_id": "W-900011", "txn_date": "2025-03-18", "remitter_bic": "SBICUS33", "beneficiary_bic": "SBICINBB", "correspondent_country": "IND", "jurisdiction_risk_score": 0.37, "wire_amount_usd": 21000.0, "pep_flag": 0, "sar_filed": 0, "structuring_alert": 0},
            {"wire_id": "W-900012", "txn_date": "2025-03-19", "remitter_bic": "DNBANOKK", "beneficiary_bic": "ESSESESS", "correspondent_country": "SWE", "jurisdiction_risk_score": 0.11, "wire_amount_usd": 5400.0, "pep_flag": 0, "sar_filed": 0, "structuring_alert": 0},
        ],
    },
    # 16) Scorecard development sample (Siddiqi / Moody's monotone WoE binning)
    {
        "name": "scorecard_monotonic_woe_binning",
        "modeled_after": "Siddiqi Credit Risk Scorecards / Moody's Analytics ML scorecard binning",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "hard_inquiries_12m has strongly non-monotone W-shaped WoE (thin-file 0s and credit-hungry 6-9s both default; 1-2 is safe) while fico/utilization stay cleanly monotone",
        "expected_detection": "BNK-FIND-09 must escalate to warning, name hard_inquiries_12m, and pin its monotone_constraint to 0",
        "metadata": {},
        "rows": [
            {"customer_id": "SC-0001", "hard_inquiries_12m": 0, "fico_score": 640, "credit_utilization": 0.55, "monthly_income": 5200.0, "loan_amount": 9500.0, "dti": 0.42, "is_default": 1},
            {"customer_id": "SC-0002", "hard_inquiries_12m": 0, "fico_score": 649, "credit_utilization": 0.58, "monthly_income": 6100.0, "loan_amount": 12500.0, "dti": 0.44, "is_default": 1},
            {"customer_id": "SC-0003", "hard_inquiries_12m": 0, "fico_score": 653, "credit_utilization": 0.62, "monthly_income": 4800.0, "loan_amount": 11000.0, "dti": 0.45, "is_default": 1},
            {"customer_id": "SC-0004", "hard_inquiries_12m": 0, "fico_score": 645, "credit_utilization": 0.26, "monthly_income": 6600.0, "loan_amount": 8000.0, "dti": 0.32, "is_default": 0},
            {"customer_id": "SC-0005", "hard_inquiries_12m": 1, "fico_score": 648, "credit_utilization": 0.10, "monthly_income": 7300.0, "loan_amount": 16000.0, "dti": 0.22, "is_default": 0},
            {"customer_id": "SC-0006", "hard_inquiries_12m": 1, "fico_score": 652, "credit_utilization": 0.14, "monthly_income": 6900.0, "loan_amount": 12000.0, "dti": 0.35, "is_default": 0},
            {"customer_id": "SC-0007", "hard_inquiries_12m": 1, "fico_score": 658, "credit_utilization": 0.18, "monthly_income": 8100.0, "loan_amount": 19000.0, "dti": 0.27, "is_default": 0},
            {"customer_id": "SC-0008", "hard_inquiries_12m": 2, "fico_score": 662, "credit_utilization": 0.22, "monthly_income": 6200.0, "loan_amount": 10500.0, "dti": 0.38, "is_default": 0},
            {"customer_id": "SC-0009", "hard_inquiries_12m": 2, "fico_score": 668, "credit_utilization": 0.26, "monthly_income": 7800.0, "loan_amount": 15000.0, "dti": 0.18, "is_default": 0},
            {"customer_id": "SC-0010", "hard_inquiries_12m": 1, "fico_score": 675, "credit_utilization": 0.30, "monthly_income": 7000.0, "loan_amount": 13000.0, "dti": 0.30, "is_default": 0},
            {"customer_id": "SC-0011", "hard_inquiries_12m": 2, "fico_score": 690, "credit_utilization": 0.34, "monthly_income": 9100.0, "loan_amount": 21000.0, "dti": 0.25, "is_default": 0},
            {"customer_id": "SC-0012", "hard_inquiries_12m": 2, "fico_score": 700, "credit_utilization": 0.38, "monthly_income": 6400.0, "loan_amount": 17500.0, "dti": 0.36, "is_default": 0},
            {"customer_id": "SC-0013", "hard_inquiries_12m": 6, "fico_score": 660, "credit_utilization": 0.66, "monthly_income": 4400.0, "loan_amount": 9000.0, "dti": 0.43, "is_default": 1},
            {"customer_id": "SC-0014", "hard_inquiries_12m": 6, "fico_score": 665, "credit_utilization": 0.42, "monthly_income": 8600.0, "loan_amount": 15500.0, "dti": 0.16, "is_default": 0},
            {"customer_id": "SC-0015", "hard_inquiries_12m": 7, "fico_score": 670, "credit_utilization": 0.70, "monthly_income": 5500.0, "loan_amount": 10000.0, "dti": 0.41, "is_default": 1},
            {"customer_id": "SC-0016", "hard_inquiries_12m": 7, "fico_score": 710, "credit_utilization": 0.46, "monthly_income": 6300.0, "loan_amount": 18500.0, "dti": 0.24, "is_default": 0},
            {"customer_id": "SC-0017", "hard_inquiries_12m": 8, "fico_score": 720, "credit_utilization": 0.74, "monthly_income": 5800.0, "loan_amount": 13500.0, "dti": 0.40, "is_default": 1},
            {"customer_id": "SC-0018", "hard_inquiries_12m": 8, "fico_score": 730, "credit_utilization": 0.50, "monthly_income": 8800.0, "loan_amount": 20000.0, "dti": 0.29, "is_default": 0},
            {"customer_id": "SC-0019", "hard_inquiries_12m": 9, "fico_score": 740, "credit_utilization": 0.53, "monthly_income": 7500.0, "loan_amount": 17000.0, "dti": 0.21, "is_default": 0},
            {"customer_id": "SC-0020", "hard_inquiries_12m": 9, "fico_score": 750, "credit_utilization": 0.57, "monthly_income": 6700.0, "loan_amount": 23000.0, "dti": 0.34, "is_default": 0},
        ],
    },
    # 17) Vintage monitoring tape with a hard bureau-score distribution shift (PSI)
    {
        "name": "portfolio_psi_drift_monitoring",
        "modeled_after": "Siddiqi PSI monitoring / Freddie Mac vintage cohort scorecards",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "ext_source_2 collapses from 0.55-0.80 (first 14 months) to 0.02-0.12 (last 6 months); other features stay stable",
        "expected_detection": "BNK-FIND-08 must fire at warning severity with ext_source_2 as the top drifting feature",
        "metadata": {},
        "rows": [
            {"customer_id": "PSI-001", "statement_date": "2024-01-31", "bureau_score": 650, "credit_utilization": 0.62, "annual_income": 45000.0, "ext_source_2": 0.55, "loan_amount": 12000.0, "is_default": 1},
            {"customer_id": "PSI-002", "statement_date": "2024-02-29", "bureau_score": 665, "credit_utilization": 0.58, "annual_income": 52000.0, "ext_source_2": 0.58, "loan_amount": 15000.0, "is_default": 1},
            {"customer_id": "PSI-003", "statement_date": "2024-03-31", "bureau_score": 672, "credit_utilization": 0.55, "annual_income": 48000.0, "ext_source_2": 0.60, "loan_amount": 13500.0, "is_default": 1},
            {"customer_id": "PSI-004", "statement_date": "2024-04-30", "bureau_score": 680, "credit_utilization": 0.48, "annual_income": 61000.0, "ext_source_2": 0.62, "loan_amount": 18000.0, "is_default": 0},
            {"customer_id": "PSI-005", "statement_date": "2024-05-31", "bureau_score": 690, "credit_utilization": 0.45, "annual_income": 58000.0, "ext_source_2": 0.65, "loan_amount": 16000.0, "is_default": 0},
            {"customer_id": "PSI-006", "statement_date": "2024-06-30", "bureau_score": 700, "credit_utilization": 0.42, "annual_income": 67000.0, "ext_source_2": 0.67, "loan_amount": 21000.0, "is_default": 0},
            {"customer_id": "PSI-007", "statement_date": "2024-07-31", "bureau_score": 705, "credit_utilization": 0.40, "annual_income": 72000.0, "ext_source_2": 0.70, "loan_amount": 24000.0, "is_default": 0},
            {"customer_id": "PSI-008", "statement_date": "2024-08-31", "bureau_score": 712, "credit_utilization": 0.38, "annual_income": 69000.0, "ext_source_2": 0.72, "loan_amount": 19000.0, "is_default": 0},
            {"customer_id": "PSI-009", "statement_date": "2024-09-30", "bureau_score": 720, "credit_utilization": 0.35, "annual_income": 75000.0, "ext_source_2": 0.74, "loan_amount": 26000.0, "is_default": 0},
            {"customer_id": "PSI-010", "statement_date": "2024-10-31", "bureau_score": 728, "credit_utilization": 0.34, "annual_income": 71000.0, "ext_source_2": 0.76, "loan_amount": 22000.0, "is_default": 0},
            {"customer_id": "PSI-011", "statement_date": "2024-11-30", "bureau_score": 735, "credit_utilization": 0.32, "annual_income": 78000.0, "ext_source_2": 0.77, "loan_amount": 28000.0, "is_default": 0},
            {"customer_id": "PSI-012", "statement_date": "2024-12-31", "bureau_score": 742, "credit_utilization": 0.30, "annual_income": 82000.0, "ext_source_2": 0.78, "loan_amount": 25000.0, "is_default": 0},
            {"customer_id": "PSI-013", "statement_date": "2025-01-31", "bureau_score": 750, "credit_utilization": 0.28, "annual_income": 86000.0, "ext_source_2": 0.79, "loan_amount": 31000.0, "is_default": 0},
            {"customer_id": "PSI-014", "statement_date": "2025-02-28", "bureau_score": 760, "credit_utilization": 0.26, "annual_income": 91000.0, "ext_source_2": 0.80, "loan_amount": 34000.0, "is_default": 0},
            {"customer_id": "PSI-015", "statement_date": "2025-03-31", "bureau_score": 655, "credit_utilization": 0.52, "annual_income": 52000.0, "ext_source_2": 0.02, "loan_amount": 12500.0, "is_default": 1},
            {"customer_id": "PSI-016", "statement_date": "2025-04-30", "bureau_score": 675, "credit_utilization": 0.49, "annual_income": 58000.0, "ext_source_2": 0.04, "loan_amount": 16500.0, "is_default": 1},
            {"customer_id": "PSI-017", "statement_date": "2025-05-31", "bureau_score": 698, "credit_utilization": 0.44, "annual_income": 63000.0, "ext_source_2": 0.05, "loan_amount": 20000.0, "is_default": 1},
            {"customer_id": "PSI-018", "statement_date": "2025-06-30", "bureau_score": 715, "credit_utilization": 0.36, "annual_income": 66000.0, "ext_source_2": 0.08, "loan_amount": 23500.0, "is_default": 0},
            {"customer_id": "PSI-019", "statement_date": "2025-07-31", "bureau_score": 730, "credit_utilization": 0.31, "annual_income": 74000.0, "ext_source_2": 0.10, "loan_amount": 27000.0, "is_default": 0},
            {"customer_id": "PSI-020", "statement_date": "2025-08-31", "bureau_score": 745, "credit_utilization": 0.27, "annual_income": 85000.0, "ext_source_2": 0.12, "loan_amount": 32000.0, "is_default": 0},
        ],
    },
    # 18) HMDA-style mortgage disclosure tape (ECOA/Reg B fair-lending exposure)
    {
        "name": "hmda_home_mortgage_disclosure",
        "modeled_after": "FFIEC Home Mortgage Disclosure Act (HMDA) loan-application registry",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "applicant_sex (1=male, 2=female) drives denials: female approval 1/6 vs male 5/6 -> AIR=0.20; zip_code + applicant_race proxies present",
        "expected_detection": "BNK-GATE-07 must fail (warning) listing applicant_sex/applicant_race with AIR=0.20 below the four-fifths threshold",
        "metadata": {},
        "rows": [
            {"loan_id": "HMDA-0001", "loan_amount": 320000.0, "applicant_income": 95000.0, "debt_to_income": 0.28, "fico_score": 760, "interest_rate": 4.25, "loan_term": 360, "applicant_sex": 1, "applicant_race": 5, "applicant_age": 42, "zip_code": "90210", "application_denied": 0},
            {"loan_id": "HMDA-0002", "loan_amount": 285000.0, "applicant_income": 88000.0, "debt_to_income": 0.31, "fico_score": 745, "interest_rate": 4.40, "loan_term": 360, "applicant_sex": 1, "applicant_race": 5, "applicant_age": 38, "zip_code": "10025", "application_denied": 0},
            {"loan_id": "HMDA-0003", "loan_amount": 410000.0, "applicant_income": 102000.0, "debt_to_income": 0.34, "fico_score": 730, "interest_rate": 4.60, "loan_term": 360, "applicant_sex": 1, "applicant_race": 3, "applicant_age": 45, "zip_code": "60614", "application_denied": 0},
            {"loan_id": "HMDA-0004", "loan_amount": 240000.0, "applicant_income": 61000.0, "debt_to_income": 0.41, "fico_score": 715, "interest_rate": 4.90, "loan_term": 360, "applicant_sex": 1, "applicant_race": 5, "applicant_age": 51, "zip_code": "77002", "application_denied": 1},
            {"loan_id": "HMDA-0005", "loan_amount": 350000.0, "applicant_income": 99000.0, "debt_to_income": 0.30, "fico_score": 750, "interest_rate": 4.35, "loan_term": 360, "applicant_sex": 1, "applicant_race": 2, "applicant_age": 36, "zip_code": "30309", "application_denied": 0},
            {"loan_id": "HMDA-0006", "loan_amount": 300000.0, "applicant_income": 94000.0, "debt_to_income": 0.33, "fico_score": 725, "interest_rate": 4.55, "loan_term": 360, "applicant_sex": 1, "applicant_race": 3, "applicant_age": 47, "zip_code": "98109", "application_denied": 0},
            {"loan_id": "HMDA-0007", "loan_amount": 330000.0, "applicant_income": 97000.0, "debt_to_income": 0.29, "fico_score": 740, "interest_rate": 4.45, "loan_term": 360, "applicant_sex": 2, "applicant_race": 5, "applicant_age": 40, "zip_code": "02116", "application_denied": 1},
            {"loan_id": "HMDA-0008", "loan_amount": 275000.0, "applicant_income": 86000.0, "debt_to_income": 0.32, "fico_score": 720, "interest_rate": 4.70, "loan_term": 360, "applicant_sex": 2, "applicant_race": 3, "applicant_age": 34, "zip_code": "19106", "application_denied": 1},
            {"loan_id": "HMDA-0009", "loan_amount": 360000.0, "applicant_income": 101000.0, "debt_to_income": 0.27, "fico_score": 735, "interest_rate": 4.50, "loan_term": 360, "applicant_sex": 2, "applicant_race": 2, "applicant_age": 44, "zip_code": "80202", "application_denied": 1},
            {"loan_id": "HMDA-0010", "loan_amount": 220000.0, "applicant_income": 59000.0, "debt_to_income": 0.43, "fico_score": 710, "interest_rate": 4.95, "loan_term": 360, "applicant_sex": 2, "applicant_race": 5, "applicant_age": 49, "zip_code": "85004", "application_denied": 1},
            {"loan_id": "HMDA-0011", "loan_amount": 395000.0, "applicant_income": 108000.0, "debt_to_income": 0.26, "fico_score": 755, "interest_rate": 4.30, "loan_term": 360, "applicant_sex": 2, "applicant_race": 3, "applicant_age": 39, "zip_code": "94103", "application_denied": 0},
            {"loan_id": "HMDA-0012", "loan_amount": 310000.0, "applicant_income": 92000.0, "debt_to_income": 0.35, "fico_score": 726, "interest_rate": 4.65, "loan_term": 360, "applicant_sex": 2, "applicant_race": 2, "applicant_age": 43, "zip_code": "78701", "application_denied": 1},
        ],
    },
    # 19) PD calibration / EL hygiene monitoring tape (Basel PD monitoring)
    {
        "name": "scorecard_pd_calibration_monitoring",
        "modeled_after": "Basel PD calibration monitoring (Souza et al. Brier/isotonic recalibration)",
        "expected_sub_domain": "credit_risk_and_default",
        "flaw_injected": "pd_model predicts ~2-5% for everyone while realized defaults run 33%; no lgd column (silent 45% default), undrawn commitments ignored by raw EAD",
        "expected_detection": "BNK-FIND-04 must report a miscalibrated Brier + reliability table, echo the LGD=45% assumption, and fold CCF 0.75 x undrawn into EAD",
        "metadata": {},
        "rows": [
            {"customer_id": "CAL-001", "observation_date": "2025-01-31", "bureau_score": 765, "credit_utilization": 0.22, "ead_drawn": 250000.0, "undrawn_commitment": 50000.0, "pd_model": 0.031, "is_default": 0},
            {"customer_id": "CAL-002", "observation_date": "2025-02-28", "bureau_score": 635, "credit_utilization": 0.78, "ead_drawn": 180000.0, "undrawn_commitment": 20000.0, "pd_model": 0.045, "is_default": 1},
            {"customer_id": "CAL-003", "observation_date": "2025-03-31", "bureau_score": 748, "credit_utilization": 0.31, "ead_drawn": 300000.0, "undrawn_commitment": 80000.0, "pd_model": 0.022, "is_default": 0},
            {"customer_id": "CAL-004", "observation_date": "2025-04-30", "bureau_score": 722, "credit_utilization": 0.44, "ead_drawn": 220000.0, "undrawn_commitment": 30000.0, "pd_model": 0.029, "is_default": 0},
            {"customer_id": "CAL-005", "observation_date": "2025-05-31", "bureau_score": 618, "credit_utilization": 0.85, "ead_drawn": 150000.0, "undrawn_commitment": 10000.0, "pd_model": 0.052, "is_default": 1},
            {"customer_id": "CAL-006", "observation_date": "2025-06-30", "bureau_score": 780, "credit_utilization": 0.18, "ead_drawn": 340000.0, "undrawn_commitment": 90000.0, "pd_model": 0.018, "is_default": 0},
            {"customer_id": "CAL-007", "observation_date": "2025-07-31", "bureau_score": 702, "credit_utilization": 0.51, "ead_drawn": 260000.0, "undrawn_commitment": 40000.0, "pd_model": 0.036, "is_default": 0},
            {"customer_id": "CAL-008", "observation_date": "2025-08-31", "bureau_score": 648, "credit_utilization": 0.72, "ead_drawn": 200000.0, "undrawn_commitment": 25000.0, "pd_model": 0.048, "is_default": 1},
            {"customer_id": "CAL-009", "observation_date": "2025-09-30", "bureau_score": 790, "credit_utilization": 0.15, "ead_drawn": 380000.0, "undrawn_commitment": 95000.0, "pd_model": 0.015, "is_default": 0},
            {"customer_id": "CAL-010", "observation_date": "2025-10-31", "bureau_score": 738, "credit_utilization": 0.38, "ead_drawn": 280000.0, "undrawn_commitment": 60000.0, "pd_model": 0.025, "is_default": 0},
            {"customer_id": "CAL-011", "observation_date": "2025-11-30", "bureau_score": 655, "credit_utilization": 0.66, "ead_drawn": 210000.0, "undrawn_commitment": 15000.0, "pd_model": 0.041, "is_default": 1},
            {"customer_id": "CAL-012", "observation_date": "2025-12-31", "bureau_score": 772, "credit_utilization": 0.26, "ead_drawn": 320000.0, "undrawn_commitment": 70000.0, "pd_model": 0.027, "is_default": 0},
        ],
    },
    # 20) Multi-day smurfing wire tape (no single row near the CTR band)
    {
        "name": "aml_multi_day_smurfing_wire_tape",
        "modeled_after": "FinCEN structuring typologies / IRS IRM 4.26.13 smurfing (multi-day, any-amount)",
        "expected_sub_domain": "transaction_fraud_and_aml",
        "flaw_injected": "SMRFUS33 sends 3x ~$4.2k wires within 5 days ($12,650 total) - every row far below the [$8k,$10k) single-row band",
        "expected_detection": "BNK-FIND-03 must flag the multi-day structuring cluster via 7-day aggregation even with zero single-row band hits",
        "metadata": {},
        "rows": [
            {"wire_id": "SW-700001", "txn_date": "2025-06-02", "remitter_bic": "SMRFUS33", "beneficiary_bic": "VPBKVGSX", "correspondent_country": "VGB", "jurisdiction_risk_score": 0.88, "wire_amount_usd": 4200.0, "pep_flag": 1, "sar_filed": 1},
            {"wire_id": "SW-700002", "txn_date": "2025-06-04", "remitter_bic": "SMRFUS33", "beneficiary_bic": "VPBKVGSX", "correspondent_country": "VGB", "jurisdiction_risk_score": 0.90, "wire_amount_usd": 4150.0, "pep_flag": 1, "sar_filed": 1},
            {"wire_id": "SW-700003", "txn_date": "2025-06-06", "remitter_bic": "SMRFUS33", "beneficiary_bic": "VPBKVGSX", "correspondent_country": "VGB", "jurisdiction_risk_score": 0.92, "wire_amount_usd": 4300.0, "pep_flag": 1, "sar_filed": 1},
            {"wire_id": "SW-700004", "txn_date": "2025-06-03", "remitter_bic": "CITIUS33", "beneficiary_bic": "DEUTDEFF", "correspondent_country": "DEU", "jurisdiction_risk_score": 0.12, "wire_amount_usd": 15000.0, "pep_flag": 0, "sar_filed": 0},
            {"wire_id": "SW-700005", "txn_date": "2025-06-05", "remitter_bic": "BOFAUS3N", "beneficiary_bic": "MHCBCATT", "correspondent_country": "CAN", "jurisdiction_risk_score": 0.15, "wire_amount_usd": 6000.0, "pep_flag": 0, "sar_filed": 0},
            {"wire_id": "SW-700006", "txn_date": "2025-06-09", "remitter_bic": "BOFAUS3N", "beneficiary_bic": "MHCBCATT", "correspondent_country": "CAN", "jurisdiction_risk_score": 0.16, "wire_amount_usd": 3500.0, "pep_flag": 0, "sar_filed": 0},
            {"wire_id": "SW-700007", "txn_date": "2025-06-10", "remitter_bic": "BNPAFRPP", "beneficiary_bic": "ABNANL2A", "correspondent_country": "NLD", "jurisdiction_risk_score": 0.18, "wire_amount_usd": 22000.0, "pep_flag": 0, "sar_filed": 0},
            {"wire_id": "SW-700008", "txn_date": "2025-06-12", "remitter_bic": "UBSWCHZH", "beneficiary_bic": "UBSWCHZH", "correspondent_country": "CHE", "jurisdiction_risk_score": 0.14, "wire_amount_usd": 2750.0, "pep_flag": 0, "sar_filed": 0},
            {"wire_id": "SW-700009", "txn_date": "2025-06-13", "remitter_bic": "DBSASMSX", "beneficiary_bic": "SBICINBB", "correspondent_country": "SGP", "jurisdiction_risk_score": 0.22, "wire_amount_usd": 5200.0, "pep_flag": 0, "sar_filed": 0},
            {"wire_id": "SW-700010", "txn_date": "2025-06-16", "remitter_bic": "MHCBCATT", "beneficiary_bic": "BNPABE22", "correspondent_country": "BEL", "jurisdiction_risk_score": 0.20, "wire_amount_usd": 7400.0, "pep_flag": 0, "sar_filed": 0},
            {"wire_id": "SW-700011", "txn_date": "2025-06-18", "remitter_bic": "HSBCGB2L", "beneficiary_bic": "HSBCHKHH", "correspondent_country": "HKG", "jurisdiction_risk_score": 0.41, "wire_amount_usd": 3100.0, "pep_flag": 0, "sar_filed": 0},
            {"wire_id": "SW-700012", "txn_date": "2025-06-20", "remitter_bic": "SBICUS33", "beneficiary_bic": "ICICINBB", "correspondent_country": "IND", "jurisdiction_risk_score": 0.37, "wire_amount_usd": 1900.0, "pep_flag": 0, "sar_filed": 0},
        ],
    },
]

_DATASET_BY_NAME: dict[str, dict[str, Any]] = {ds["name"]: ds for ds in BANKING_SWARM_DATASETS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _orchestrate(ds: dict[str, Any]):
    orchestrator = HarnessOrchestrator()
    return orchestrator.orchestrate(
        OrchestrationRequest(
            dataset_name=ds["name"],
            rows=ds["rows"],
            metadata=ds.get("metadata") or {},
        )
    )


def _gate(payload, gate_id: str):
    for res in payload.gate_results:
        if res.gate_id == gate_id:
            return res
    return None


def _finding(payload, finding_id: str):
    for f in payload.real_data_findings:
        if f.finding_id == finding_id:
            return f
    return None


def _ignored_columns(payload) -> set[str]:
    return {col for fg in payload.what_to_ignore for col in fg.matched_columns}


def _critical_columns(payload) -> set[str]:
    return {col for fg in payload.what_is_critical for col in fg.matched_columns}


def _assert_core_routing(ds: dict[str, Any], resp) -> None:
    """Assert end-to-end routing, affinity dominance, and compiled payload structure."""
    assert resp.routing_decision.primary_industry == IndustryType.BANKING, (
        f"{ds['name']} routed to {resp.routing_decision.primary_industry}"
    )
    scores = resp.routing_decision.scores
    assert scores.get("banking") == max(scores.values()), (
        f"{ds['name']} banking score {scores.get('banking')} not dominant: {scores}"
    )
    assert scores.get("banking", 0.0) >= 0.5

    payload = resp.primary_harness
    assert payload.industry == IndustryType.BANKING
    assert payload.sub_domain == ds["expected_sub_domain"], (
        f"{ds['name']} sub_domain={payload.sub_domain}, expected {ds['expected_sub_domain']}"
    )
    assert "BANKING" in payload.system_prompt_directive

    harness = BankingHarness()
    profile = profile_tabular_data(ds["name"], ds["rows"], metadata=ds.get("metadata") or {})
    affinity = harness.detect_affinity(profile)
    assert affinity >= 0.7, f"{ds['name']} banking affinity {affinity} < 0.7"
    assert harness.detect_sub_domain(profile) == ds["expected_sub_domain"]

    assert len(payload.what_is_critical) >= 3
    assert len(payload.what_to_ignore) >= 2
    assert len(payload.analysis_angles) >= 6
    assert len(payload.quality_gates) >= 6
    assert len(payload.real_data_findings) >= 2
    return payload


# ---------------------------------------------------------------------------
# Shape / structure meta-test
# ---------------------------------------------------------------------------


def test_swarm_banking_dataset_shape_requirements() -> None:
    """All 20 benchmark datasets satisfy the brief's shape contract (8-20 rows, 8-14 cols)."""
    assert len(BANKING_SWARM_DATASETS) == 20
    names = [ds["name"] for ds in BANKING_SWARM_DATASETS]
    assert len(set(names)) == 20
    for ds in BANKING_SWARM_DATASETS:
        rows = ds["rows"]
        assert 8 <= len(rows) <= 20, f"{ds['name']} has {len(rows)} rows"
        col_counts = {len(r) for r in rows}
        assert max(col_counts) <= 14, f"{ds['name']} has up to {max(col_counts)} columns"
        assert len(rows[0]) >= 8, f"{ds['name']} has only {len(rows[0])} columns"
        assert ds["expected_sub_domain"] in BANKING_SUB_DOMAINS


# ---------------------------------------------------------------------------
# Per-dataset behavioral tests
# ---------------------------------------------------------------------------


def test_01_amex_credit_default_groupkfold_panel() -> None:
    ds = _DATASET_BY_NAME["amex_credit_default"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: repeated customer statements require entity-grouped splitting.
    gate06 = _gate(payload, "BNK-GATE-06")
    assert gate06 is not None and gate06.passed is True
    assert "GroupKFold" in gate06.details
    assert "Repeated entity rows" in gate06.details
    assert "customer_ID" in gate06.affected_columns

    # No leakage columns in this panel -> blocker gate must stay green (specificity).
    gate01 = _gate(payload, "BNK-GATE-01")
    assert gate01 is not None and gate01.passed is True

    # Entity velocity finding must observe multi-statement customers.
    f03 = _finding(payload, "BNK-FIND-03")
    assert f03 is not None
    assert "max records per entity=3" in f03.interpretation


def test_02_home_credit_default_risk_bureau_missingness_and_sentinel() -> None:
    ds = _DATASET_BY_NAME["home_credit_default_risk"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw 1: EXT_SOURCE_1 thin-file bureau missingness (7/12 null > 50%).
    gate04 = _gate(payload, "BNK-GATE-04")
    assert gate04 is not None and gate04.passed is False
    assert "EXT_SOURCE_1" in gate04.affected_columns

    # Flaw 2: Home Credit DAYS_EMPLOYED=365243 pensioner sentinel.
    f07 = _finding(payload, "BNK-FIND-07")
    assert f07 is not None
    assert f07.severity == "warning"
    assert "DAYS_EMPLOYED" in f07.affected_columns

    # No leakage columns -> blocker gate green; payment-burden distress scanned.
    assert _gate(payload, "BNK-GATE-01").passed is True
    assert _finding(payload, "BNK-FIND-02") is not None


def test_03_ieee_cis_payment_fraud_extreme_imbalance() -> None:
    ds = _DATASET_BY_NAME["ieee_cis_payment_fraud"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: extreme class imbalance (population fraud rate 3.5%).
    gate05 = _gate(payload, "BNK-GATE-05")
    assert gate05 is not None and gate05.passed is False
    assert "isFraud" in gate05.affected_columns
    assert "metadata event rate=0.0350" in gate05.details
    assert "PR-AUC" in gate05.details
    assert "ROC-AUC" in gate05.details

    # High-cardinality TransactionID surrogate must be quarantined.
    assert "TransactionID" in _ignored_columns(payload)

    # No leakage columns -> blocker gate green.
    assert _gate(payload, "BNK-GATE-01").passed is True


def test_04_lending_club_p2p_post_default_leakage() -> None:
    ds = _DATASET_BY_NAME["lending_club_p2p"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: post-default leakage columns.
    gate01 = _gate(payload, "BNK-GATE-01")
    assert gate01 is not None and gate01.passed is False
    assert gate01.severity == "blocker"
    assert {"recoveries", "charge_off_date"} <= set(gate01.affected_columns)

    ignored = _ignored_columns(payload)
    assert {"recoveries", "charge_off_date"} <= ignored
    assert not ({"recoveries", "charge_off_date"} & _critical_columns(payload))

    # IV screening must escalate to critical leakage alert.
    f01 = _finding(payload, "BNK-FIND-01")
    assert f01 is not None
    assert f01.severity == "critical"
    assert "recoveries" in f01.affected_columns
    assert "charge_off_date" in f01.affected_columns

    # The target itself must be flagged critical.
    assert "loan_status" in _critical_columns(payload)


def test_05_give_me_some_credit_sentinels_and_extremes() -> None:
    ds = _DATASET_BY_NAME["give_me_some_credit"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: 96/98 delinquency sentinels, age 0, RUOUL 3210.
    f07 = _finding(payload, "BNK-FIND-07")
    assert f07 is not None
    assert f07.severity == "warning"
    affected = set(f07.affected_columns)
    assert {
        "RevolvingUtilizationOfUnsecuredLines",
        "age",
        "NumberOfTime30_59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
    } <= affected

    # MonthlyIncome 25% missing is real but below the 50% blocker threshold.
    gate04 = _gate(payload, "BNK-GATE-04")
    assert gate04 is not None and gate04.passed is True

    # Target guidance must call out SeriousDlqin2yrs.
    assert "SeriousDlqin2yrs" in _critical_columns(payload)


def test_06_taiwan_credit_card_default_missing_entity_key() -> None:
    ds = _DATASET_BY_NAME["default_of_credit_card_clients_taiwan"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: no customer/entity key -> GroupKFold cannot be enforced.
    gate06 = _gate(payload, "BNK-GATE-06")
    assert gate06 is not None and gate06.passed is False
    assert "GroupKFold" in gate06.details
    assert "No customer entity" in gate06.details

    # Clean data: blocker gates stay green (specificity control).
    assert _gate(payload, "BNK-GATE-01").passed is True
    assert _gate(payload, "BNK-GATE-02").passed is True

    # True positive for the ECOA fair-lending gate: the real UCI Taiwan schema ships
    # SEX / MARRIAGE prohibited-basis columns (plus AGE proxy) which BNK-GATE-07 must flag.
    gate07 = _gate(payload, "BNK-GATE-07")
    assert gate07 is not None
    assert gate07.passed is False
    assert gate07.severity == "warning"
    assert {"SEX", "MARRIAGE", "AGE"} <= set(gate07.affected_columns)
    assert "ECOA" in gate07.details or "Reg B" in gate07.details
    assert "adverse-action" in gate07.details.lower() or "1002.9" in gate07.details

    assert "default_payment_next_month" in _critical_columns(payload)
    assert _finding(payload, "BNK-FIND-01") is not None


def test_07_german_credit_statlog_clean_control() -> None:
    ds = _DATASET_BY_NAME["german_credit_statlog"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Clean control: all blocker/warning gates pass.
    for gate_id in ("BNK-GATE-01", "BNK-GATE-02", "BNK-GATE-05"):
        gate = _gate(payload, gate_id)
        assert gate is not None, f"missing {gate_id}"
        assert gate.passed is True, f"{gate_id} failed: {gate.details}"

    # UCI 1=good / 2=bad coding must decode to a 33.33% event rate, not 100%.
    f04 = _finding(payload, "BNK-FIND-04")
    assert f04 is not None
    assert "33.33%" in f04.interpretation
    assert isinstance(f04.metric_value, float) and f04.metric_value > 0

    # `class` target and core credit drivers must be flagged critical.
    critical = _critical_columns(payload)
    assert {"class", "credit_amount", "installment_rate", "credit_history"} <= critical

    # Round-3 negative controls on the clean dataset: the `age` column is an ECOA
    # permitted-but-restricted proxy (not a prohibited basis), so BNK-GATE-07 passes
    # with guidance instead of failing; no timestamp exists so no PSI drift fires;
    # top-IV features are monotone after coarse-classing (WoE engine stays quiet).
    gate07 = _gate(payload, "BNK-GATE-07")
    assert gate07 is not None and gate07.passed is True
    assert "age" in gate07.affected_columns
    assert "1002.12" in gate07.details  # ECOA age caveat, not a hard failure
    assert _finding(payload, "BNK-FIND-08") is None
    f09 = _finding(payload, "BNK-FIND-09")
    assert f09 is not None
    assert f09.severity == "insight"
    assert f09.metric_value["monotone_constraints"]  # direction hints emitted
    assert f09.interpretation.count("NON-MONOTONE") == 0


def test_08_ulb_paysim_fraud_post_outcome_column() -> None:
    ds = _DATASET_BY_NAME["ulb_credit_card_fraud_paysim_graph"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: post-outcome fraud_confirmed_after_review column.
    gate01 = _gate(payload, "BNK-GATE-01")
    assert gate01 is not None and gate01.passed is False
    assert gate01.severity == "blocker"
    assert "fraud_confirmed_after_review" in gate01.affected_columns
    assert "fraud_confirmed_after_review" in _ignored_columns(payload)

    # IV screening must quarantine it as suspicious leakage.
    f01 = _finding(payload, "BNK-FIND-01")
    assert f01 is not None
    assert f01.severity == "critical"
    assert "fraud_confirmed_after_review" in f01.affected_columns


def test_09_fannie_mae_temporal_leakage_application_vs_disbursement() -> None:
    ds = _DATASET_BY_NAME["fannie_mae_single_family_loans"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: disbursement_date populated after the application observation point.
    f05 = _finding(payload, "BNK-FIND-05")
    assert f05 is not None
    assert f05.severity == "warning"
    assert "application_date" in f05.affected_columns
    assert "disbursement_date" in f05.affected_columns
    assert "temporal" in f05.title.lower() or "leakage" in f05.title.lower()
    assert "Out-of-Time" in f05.recommended_action

    # No leakage-named columns: blocker stays green; APR bounds respected.
    assert _gate(payload, "BNK-GATE-01").passed is True
    assert _gate(payload, "BNK-GATE-03").passed is True


def test_10_freddie_mac_next_payment_status_leakage() -> None:
    ds = _DATASET_BY_NAME["freddie_mac_mortgage"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: next_payment_status is the next window's outcome (post-outcome leakage).
    gate01 = _gate(payload, "BNK-GATE-01")
    assert gate01 is not None and gate01.passed is False
    assert gate01.severity == "blocker"
    assert "next_payment_status" in gate01.affected_columns
    assert "next_payment_status" in _ignored_columns(payload)

    # IV screening must list it among suspicious leakage candidates.
    f01 = _finding(payload, "BNK-FIND-01")
    assert f01 is not None
    assert "next_payment_status" in f01.affected_columns

    # Portfolio gates stay green on balances.
    assert _gate(payload, "BNK-GATE-02").passed is True


def test_11_fico_heloc_sentinel_codes() -> None:
    ds = _DATASET_BY_NAME["fico_heloc"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Signature-based affinity for the anonymized HELOC schema.
    profile = profile_tabular_data(ds["name"], ds["rows"])
    assert BankingHarness().detect_affinity(profile) >= 0.85

    # Flaw: -7/-8/-9 sentinel codes across trade-history features.
    f07 = _finding(payload, "BNK-FIND-07")
    assert f07 is not None
    assert f07.severity == "warning"
    affected = set(f07.affected_columns)
    assert {
        "ExternalRiskEstimate",
        "MSinceOldestTradeLine",
        "MaxDelq2PublicRecLast12M",
        "NetFractionInstallBurden",
    } <= affected

    # RiskPerformance must be recognized as the supervised target (enables IV screening).
    assert _finding(payload, "BNK-FIND-01") is not None


def test_12_bnp_paribas_cardif_claims_mixed_currency() -> None:
    ds = _DATASET_BY_NAME["bnp_paribas_cardif_claims"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: claim_amount mixes EUR/USD/GBP/JPY/INR denominations without FX normalization.
    f06 = _finding(payload, "BNK-FIND-06")
    assert f06 is not None
    assert f06.severity == "warning"
    assert "claim_amount" in f06.affected_columns
    assert "currency" in f06.title.lower()
    symbols = f06.metric_value["symbols"]["claim_amount"]
    assert set(symbols.split("/")) >= {"$", "€", "£"}

    # No leakage columns -> blocker stays green.
    assert _gate(payload, "BNK-GATE-01").passed is True


def test_13_santander_customer_transaction_surrogate_id() -> None:
    ds = _DATASET_BY_NAME["santander_customer_transaction"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Signature-based affinity for the anonymized Santander schema.
    profile = profile_tabular_data(ds["name"], ds["rows"])
    assert BankingHarness().detect_affinity(profile) >= 0.85

    # Flaw: ID_code is a unique high-cardinality surrogate key.
    assert "ID_code" in _ignored_columns(payload)
    entropy = _finding(payload, "sota_stat_entropy_and_cardinality_audit")
    assert entropy is not None
    assert "ID_code" in entropy.metric_value["unique_key_identifier_columns"]

    # Anonymized schema must not trip the leakage blocker.
    assert _gate(payload, "BNK-GATE-01").passed is True


def test_14_ifrs9_ecl_basel_impossible_probability() -> None:
    ds = _DATASET_BY_NAME["ifrs9_ecl_basel_enterprise_portfolio"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: pd_1yr = 1.5 (150%) is an impossible probability / mixed scale.
    f07 = _finding(payload, "BNK-FIND-07")
    assert f07 is not None
    assert f07.severity == "warning"
    assert "pd_1yr" in f07.affected_columns
    assert any("probability" in issue for issue in f07.metric_value["issues"])

    # Basel EL must still compute on positive EAD.
    f04 = _finding(payload, "BNK-FIND-04")
    assert f04 is not None
    assert isinstance(f04.metric_value, float) and f04.metric_value > 0

    # No leakage columns -> blocker stays green.
    assert _gate(payload, "BNK-GATE-01").passed is True


def test_15_aml_wire_structuring_surveillance() -> None:
    ds = _DATASET_BY_NAME["aml_wire_structuring_surveillance"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: three wires clustered just below the $10,000 CTR threshold.
    f03 = _finding(payload, "BNK-FIND-03")
    assert f03 is not None
    assert f03.severity == "warning"
    assert "structuring band [$8k-$10k) hits=3" in f03.interpretation
    assert "wire_amount_usd" in f03.affected_columns

    # Structuring alerts are flagged as the supervised target.
    assert "structuring_alert" in _critical_columns(payload)

    # Wire entity/temporal keys feed the GroupKFold guidance gate.
    gate06 = _gate(payload, "BNK-GATE-06")
    assert gate06 is not None and gate06.passed is True
    assert "GroupKFold" in gate06.details

    # Round-3 upgrade: the same 3-wire cluster must ALSO be caught by the multi-day
    # aggregation (CHASUS33 crosses $10k within a rolling 7-day window).
    assert "Multi-day structuring aggregation" in f03.interpretation
    assert "CHASUS33" in f03.interpretation
    assert "alert budget" in f03.recommended_action.lower() or "top-K" in f03.recommended_action


def test_16_scorecard_monotonic_woe_binning_non_monotone_fire() -> None:
    ds = _DATASET_BY_NAME["scorecard_monotonic_woe_binning"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: hard_inquiries_12m is W-shaped (0 inquiries = thin-file risk, 6-9 =
    # credit-hungry risk, 1-2 = safe) -> strongly non-monotone WoE across bins.
    f09 = _finding(payload, "BNK-FIND-09")
    assert f09 is not None
    assert f09.severity == "warning"
    assert "hard_inquiries_12m" in f09.affected_columns
    assert "NON-MONOTONE" in f09.interpretation
    assert f09.metric_value["strongly_non_monotone"] == ["hard_inquiries_12m"]
    detail = f09.metric_value["non_monotone_detail"]["hard_inquiries_12m"]
    assert detail["reversal_count"] >= 2
    assert detail["reversal_magnitude"] >= 1.25

    # The bin table must expose per-bin WoE for the top feature (scorecard artifact).
    assert f09.metric_value["bins"]
    assert all({"bin", "n", "goods", "bads", "woe"} <= set(b) for b in f09.metric_value["bins"])

    # monotone_constraints vector: the W-shaped feature is pinned to 0; the cleanly
    # monotone utilization driver keeps its +1 direction hint.
    mc = f09.metric_value["monotone_constraints"]
    assert mc.get("hard_inquiries_12m") == 0
    assert mc.get("credit_utilization") == 1

    # Negative control inside the same dataset: monotone companions are never
    # flagged, and IV screening still runs on the quantile engine.
    assert "fico_score" not in f09.metric_value["strongly_non_monotone"]
    assert "credit_utilization" not in f09.metric_value["strongly_non_monotone"]
    assert "monthly_income" not in f09.metric_value["strongly_non_monotone"]
    assert _finding(payload, "BNK-FIND-01") is not None


def test_17_portfolio_psi_drift_monitoring_temporal_shift() -> None:
    ds = _DATASET_BY_NAME["portfolio_psi_drift_monitoring"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: ext_source_2 collapses from 0.55-0.80 to 0.02-0.12 in the last 30% window.
    f08 = _finding(payload, "BNK-FIND-08")
    assert f08 is not None
    assert f08.severity == "warning"
    assert "ext_source_2" in f08.affected_columns
    psi_map = f08.metric_value["psi_by_feature"]
    assert psi_map["ext_source_2"] >= 0.25  # major-shift band
    assert "statement_date" in f08.metric_value["temporal_key"] or "statement_date" in f08.interpretation

    # Bands + sample-size caveat must ride along in the guidance text.
    assert "0.10" in f08.interpretation and "0.25" in f08.interpretation
    # Round-7 fact-fix: the bands are labeled as Lewis-1994 convention and every
    # drifting feature is reported with n, bin count, and a chi-square-scaled p.
    assert "Lewis 1994" in f08.interpretation
    assert "rules of thumb, not definitive" in f08.interpretation
    assert "chi-square-scaled homogeneity p-value" in f08.interpretation
    assert "0.10 <= PSI < 0.25" not in f08.metric_value["bands"]
    assert "conventional bands (Lewis 1994" in f08.metric_value["bands"]
    bins_map = f08.metric_value["psi_bin_counts"]
    p_map = f08.metric_value["chi_square_scaled_p"]
    assert bins_map["ext_source_2"] >= 2
    assert 0.0 <= p_map["ext_source_2"] <= 1.0
    assert "Type-I-error" in f08.recommended_action or "small samples" in f08.recommended_action

    # Negative control: the stable features must not be reported as drifting
    # (bureau_score / annual_income / loan_amount PSI all < 0.10; the mild
    # credit_utilization wobble is honest small-sample noise and stays out of scope).
    for stable_col in ("bureau_score", "annual_income", "loan_amount"):
        assert stable_col not in psi_map

    # No leakage columns -> blocker gate stays green; panel keys detected.
    assert _gate(payload, "BNK-GATE-01").passed is True
    assert _gate(payload, "BNK-GATE-06").passed is True


def test_18_hmda_fair_lending_protected_class_gate() -> None:
    ds = _DATASET_BY_NAME["hmda_home_mortgage_disclosure"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: applicant_sex drives the decision (male approval 5/6 vs female 1/6).
    gate07 = _gate(payload, "BNK-GATE-07")
    assert gate07 is not None
    assert gate07.passed is False
    assert gate07.severity == "warning"
    assert {"applicant_sex", "applicant_race", "applicant_age", "zip_code"} <= set(
        gate07.affected_columns
    )
    # Adverse-action reason-code duty (ECOA/Reg B / CFPB circulars) in the guidance.
    assert "1002.9" in gate07.details
    assert "2022-03" in gate07.details and "2023-03" in gate07.details

    # Four-fifths adverse-impact ratio: female approval (1/6) / male approval (5/6) = 0.20.
    assert "AIR=0.20" in gate07.details
    assert gate07.evidence["adverse_impact_ratio"] == 0.2
    assert gate07.evidence["group_favorable_rates"]["applicant_sex=2"] == 0.1667
    assert gate07.evidence["group_favorable_rates"]["applicant_sex=1"] == 0.8333

    # The denial target is recognized for downstream IV/AIR machinery.
    assert "application_denied" in _critical_columns(payload)

    # No leakage columns -> blocker stays green (fair-lending exposure is not leakage).
    assert _gate(payload, "BNK-GATE-01").passed is True


def test_19_scorecard_pd_calibration_miscalibrated_brier() -> None:
    ds = _DATASET_BY_NAME["scorecard_pd_calibration_monitoring"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: pd_model says ~2-5% while realized defaults run 33% -> miscalibrated.
    f04 = _finding(payload, "BNK-FIND-04")
    assert f04 is not None
    assert f04.severity == "warning"
    assert "Brier" in f04.interpretation
    assert "MISCALIBRATED" in f04.interpretation
    assert "mean PD=" in f04.interpretation and "observed=33.33%" in f04.interpretation
    assert "decile reliability" in f04.interpretation
    assert "isotonic" in f04.recommended_action.lower()

    # EL hygiene: silent LGD=45% assumption must be disclosed (no lgd column), and
    # EAD must fold in CCF 0.75 x undrawn_commitment on top of drawn balances.
    assert "LGD=45% assumed" in f04.interpretation
    assert "CCF 0.75" in f04.interpretation
    assert "undrawn_commitment" in f04.affected_columns

    # Drawn-only EAD = 3,090,000; + CCF x undrawn (465,000 x 0.75 = 348,750) ->
    # total EAD must exceed the drawn-only sum by exactly that 348,750.
    drawn_total = sum(r["ead_drawn"] for r in ds["rows"])
    ccf_total = 0.75 * sum(r["undrawn_commitment"] for r in ds["rows"])
    expected_ead = drawn_total + ccf_total
    assert "Total Positive EAD=" in f04.interpretation
    assert f"{expected_ead:,.2f}" in f04.interpretation
    assert isinstance(f04.metric_value, float) and f04.metric_value > 0

    # Negative controls: stable features over a 12-row window are too small for the
    # PSI screen (act window < 5 rows) and the monotone bureau/utilization drivers
    # must not trip the non-monotone alarm.
    assert _finding(payload, "BNK-FIND-08") is None
    f09 = _finding(payload, "BNK-FIND-09")
    assert f09 is not None
    assert f09.severity == "insight"
    mc = f09.metric_value["monotone_constraints"]
    assert mc.get("bureau_score") == -1
    assert mc.get("credit_utilization") == 1


def test_20_aml_multi_day_smurfing_wire_tape() -> None:
    ds = _DATASET_BY_NAME["aml_multi_day_smurfing_wire_tape"]
    resp = _orchestrate(ds)
    payload = _assert_core_routing(ds, resp)

    # Flaw: SMRFUS33 wires 3 x ~$4.2k within 5 days ($12,650) - every single row is
    # far below the [$8k, $10k) band, so only the multi-day aggregation can catch it.
    f03 = _finding(payload, "BNK-FIND-03")
    assert f03 is not None
    assert f03.severity == "warning"
    assert "hits=0" in f03.interpretation  # single-row band detector is blind here
    assert "Multi-day structuring aggregation" in f03.interpretation
    assert "SMRFUS33" in f03.interpretation
    assert "$12,650" in f03.interpretation
    assert "3 txns" in f03.interpretation

    # Alert-budget framing: dollar-weighted event share + top-K / VDR guidance.
    assert "value-detection-rate" in f03.interpretation
    assert "top-K" in f03.recommended_action or "alert budget" in f03.recommended_action.lower()

    # Control remitters must NOT form clusters: BOFAUS3N sums $9,500 (< $10k) and
    # every other originator sent a single wire.
    assert "BOFAUS3N" not in f03.interpretation

    # Wire entity/temporal keys feed the GroupKFold guidance gate; no leakage.
    gate06 = _gate(payload, "BNK-GATE-06")
    assert gate06 is not None and gate06.passed is True
    assert _gate(payload, "BNK-GATE-01").passed is True


# ---------------------------------------------------------------------------
# Round-5 REAL-DATA fix tests (banking-agent-r5)
#
# Covers the four real-data validation bugs: P0-4 target hijack (Bank
# Marketing `default` feature), pdays=999 day-offset sentinels, undocumented
# Taiwan category codes, and GMSC-style moderate string-NA missingness.
# ---------------------------------------------------------------------------


def _bank_marketing_mimic_rows() -> list[dict[str, Any]]:
    """12-row Bank-Marketing (UCI 222) mimic with the exact P0-4 hijack shape.

    `default` is the 3-state credit-status FEATURE (no/unknown/yes); `y` is the
    binary subscription outcome. The old engine anchored on `default` (first
    target-token match) and computed nonsense IV=13.18 against it.
    """
    default_states = ["no", "no", "unknown", "no", "yes", "no", "unknown", "no", "no", "yes", "no", "unknown"]
    yes_rows = {3, 5, 7, 10}
    durations = [120, 180, 90, 320, 150, 340, 210, 380, 100, 140, 420, 160]
    rows: list[dict[str, Any]] = []
    for i in range(12):
        rows.append(
            {
                "age": 30 + (i % 25),
                "job": ["admin.", "blue-collar", "technician", "management"][i % 4],
                "marital": ["married", "single", "divorced"][i % 3],
                "education": ["university.degree", "high.school", "basic.9y"][i % 3],
                "default": default_states[i],
                "housing": ["yes", "no"][i % 2],
                "loan": ["no", "yes", "no"][i % 3],
                "duration": float(durations[i]),
                "campaign": 1 + (i % 4),
                "pdays": 999 if i % 3 else 3 + i,
                "y": "yes" if i in yes_rows else "no",
            }
        )
    return rows


def test_21_resolved_target_metadata_and_core_disambiguation_fix_default_hijack() -> None:
    """P0-4: the WoE/IV, EL and imbalance engines must anchor on the resolved label
    (`y`), never on the `default` credit-status feature — via explicit metadata
    AND via the core profiler's own name+value disambiguation."""
    ds = {
        "name": "Bank Marketing UCI 222 bank-additional-full",
        "rows": _bank_marketing_mimic_rows(),
        "metadata": {"resolved_target": "y"},
    }
    resp = _orchestrate(ds)
    payload = resp.primary_harness

    f01 = _finding(payload, "BNK-FIND-01")
    assert f01 is not None
    assert "against 'y'" in f01.interpretation, f01.interpretation
    assert "against 'default'" not in f01.interpretation
    # `duration` is the real post-outcome leak in this schema: the IV sanity bound
    # must flag it as contamination-grade rather than silently accept the number.
    assert "IV sanity bound breached" in f01.interpretation
    assert "duration (IV=" in f01.interpretation

    # EL/event-rate engine: 4/12 = 33.33% against `y`, not a degenerate 0%/20%
    # read off the `default` feature.
    f04 = _finding(payload, "BNK-FIND-04")
    assert f04 is not None
    assert "33.33%" in f04.interpretation
    assert "refused as feature-like" not in f04.interpretation

    # Same dataset WITHOUT explicit metadata: the core profiler's disambiguation
    # (outcome-ish name + binary value evidence) must still resolve `y` over the
    # ternary `default` feature — this is the real Bank Marketing scenario.
    resp2 = _orchestrate({"name": ds["name"], "rows": ds["rows"], "metadata": {}})
    f01b = _finding(resp2.primary_harness, "BNK-FIND-01")
    assert f01b is not None
    assert "against 'y'" in f01b.interpretation, f01b.interpretation


def test_22_target_ambiguity_guard_refuses_feature_like_target() -> None:
    """P0-4: a numeric-continuous / high-cardinality column that merely carries a
    target-ish NAME must be refused: 'target ambiguous' insight instead of
    nonsense IV/EL/imbalance numbers (HR 'Hit target' shape)."""
    rows = [
        {
            "customer_id": f"C{i:03d}",
            "credit_amount": 1500.0 + 137.0 * i,
            "loan_amount": 4000.0 + 250.0 * i,
            "target": 41.5 + 3.25 * i,  # continuous metric, 12 distinct values
        }
        for i in range(12)
    ]
    harness = BankingHarness()
    profile = profile_tabular_data("credit_portfolio_with_continuous_target_metric", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}

    # The refusal insight fires; the WoE/IV engine stays silent.
    f10 = findings.get("BNK-FIND-10")
    assert f10 is not None
    assert f10.severity == "insight"
    assert "Target Ambiguity" in f10.title
    assert "Target ambiguous" in f10.interpretation
    assert f10.metric_value["refused_column"] == "target"
    assert "numeric-continuous" in f10.metric_value["reason"]
    assert "BNK-FIND-01" not in findings

    # The imbalance screen skips the refused column and says why.
    gate05 = gates["BNK-GATE-05"]
    assert gate05.passed is True
    assert "refused as feature-like" in gate05.details
    assert "target" not in gate05.affected_columns

    # The EL engine refuses to estimate the event rate from it and says so.
    f04 = findings["BNK-FIND-04"]
    assert "label unresolved" in f04.interpretation
    assert "NOT estimated from it" in f04.interpretation
    assert "5.00%" in f04.interpretation  # disclosed default assumption, not a feature-derived rate

    # Explicit resolved_target metadata pointing at a feature-like column is
    # refused just the same (guard applies to the RESOLVED target).
    rows2 = [
        {
            "customer_id": f"C{i:03d}",
            "credit_amount": 1500.0 + 137.0 * i,
            "is_default": 1 if i >= 8 else 0,
        }
        for i in range(12)
    ]
    profile2 = profile_tabular_data(
        "credit_portfolio_with_hijacked_resolution",
        rows2,
        metadata={"resolved_target": "credit_amount"},
    )
    findings2 = {f.finding_id: f for f in harness.compute_real_data_findings(profile2, sample_rows=rows2)}
    f10b = findings2.get("BNK-FIND-10")
    assert f10b is not None
    assert f10b.metric_value["refused_column"] == "credit_amount"
    assert "BNK-FIND-01" not in findings2


def test_23_iv_contamination_ceiling_flags_nonsense_iv() -> None:
    """IV sanity bound: an IV far beyond the plausible scorecard ceiling (>3) is
    flagged as post-outcome leakage / target contamination, never silently
    reported as legitimate separation."""
    rows = [
        {
            "customer_id": f"K{i:03d}",
            "credit_amount": 5000.0 + 250.0 * i,
            "post_outcome_score": 1.0 if i >= 10 else 0.0,  # perfectly aligned with the label
            "is_default": 1 if i >= 10 else 0,
        }
        for i in range(20)
    ]
    harness = BankingHarness()
    profile = profile_tabular_data("scorecard_with_contaminated_feature", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}

    f01 = findings["BNK-FIND-01"]
    assert f01.severity == "critical"
    assert f01.metric_value > 3.0
    assert "IV sanity bound breached" in f01.interpretation
    assert "post_outcome_score (IV=" in f01.interpretation
    assert "misidentified target" in f01.interpretation
    assert "ceiling" in f01.interpretation
    assert "contamination-grade" in f01.recommended_action
    assert "post_outcome_score" in f01.affected_columns


def test_24_pdays_999_and_minus_one_day_offset_sentinels() -> None:
    """Day-offset sentinel family: pdays=999 (Bank Marketing 'not previously
    contacted'), pdays=-1 (old bank.csv encoding) — and a negative-control
    Home-Credit-style by-design negative day-offset column that must NOT trip."""
    harness = BankingHarness()

    # a) bank-additional-full style: 999 dominates (24/25 rows), real offsets 0..27.
    rows_a = [
        {
            "age": 30 + (i % 20),
            "duration": float(100 + 10 * i),
            "campaign": 1 + (i % 3),
            "pdays": 999 if i != 24 else 6,
            "previous": 0 if i % 4 else 1,
            "y": "yes" if i % 6 == 0 else "no",
        }
        for i in range(25)
    ]
    profile_a = profile_tabular_data("Bank Marketing UCI 222 bank-additional-full mimic", rows_a)
    findings_a = {f.finding_id: f for f in harness.compute_real_data_findings(profile_a, sample_rows=rows_a)}
    f07a = findings_a["BNK-FIND-07"]
    assert "pdays" in f07a.affected_columns
    assert any("day-offset" in s and "999" in s for s in f07a.metric_value["issues"])

    # b) old bank.csv style: pdays=-1 means 'never contacted'.
    rows_b = [
        {
            "age": 30 + (i % 20),
            "duration": float(100 + 10 * i),
            "campaign": 1 + (i % 3),
            "pdays": -1 if i != 24 else 24,
            "y": "yes" if i % 6 == 0 else "no",
        }
        for i in range(25)
    ]
    profile_b = profile_tabular_data("UCI Bank Marketing bank-full mimic", rows_b)
    findings_b = {f.finding_id: f for f in harness.compute_real_data_findings(profile_b, sample_rows=rows_b)}
    f07b = findings_b["BNK-FIND-07"]
    assert "pdays" in f07b.affected_columns
    assert any("day-offset" in s and "-1" in s for s in f07b.metric_value["issues"])

    # c) negative control: Home-Credit-style by-design negative day offsets are
    #    NOT day-offset sentinels (values avoid the -1/-7/-8/-9 marker families).
    rows_c = [
        {
            "credit_amount": 1500.0 + 137.0 * i,
            "days_since_last_delinq": float(-(10 + (i % 30))),
            "is_default": 1 if i >= 20 else 0,
        }
        for i in range(25)
    ]
    profile_c = profile_tabular_data("home_credit_bureau_history_mimic", rows_c)
    findings_c = {f.finding_id: f for f in harness.compute_real_data_findings(profile_c, sample_rows=rows_c)}
    f07c = findings_c.get("BNK-FIND-07")
    assert f07c is None or "days_since_last_delinq" not in f07c.affected_columns


def test_25_undocumented_category_codes_taiwan_style() -> None:
    """Coded-categorical audit: Taiwan UCI 350's EDUCATION 0/5/6 (UCI documents
    1..4), MARRIAGE 0 (documents 1..3), and PAY_* -2/-1 pay-duly codes must be
    listed as 'undocumented category value' warnings."""
    edu = [1] * 59 + [2] * 45 + [3] * 12 + [4] * 1 + [5] * 1 + [6] * 1 + [0] * 1
    marriage = [1] * 60 + [2] * 45 + [3] * 13 + [0] * 2
    pay0 = [-2] * 12 + [-1] * 22 + [0] * 55 + [1] * 20 + [2] * 11
    default = [1] * 26 + [0] * 94
    assert len(edu) == len(marriage) == len(pay0) == len(default) == 120
    rows = [
        {
            "LIMIT_BAL": 10000.0 + 1000.0 * (i % 50),
            "SEX": 1 + (i % 2),
            "EDUCATION": edu[i],
            "MARRIAGE": marriage[i],
            "AGE": 21 + (i % 40),
            "PAY_0": pay0[i],
            "BILL_AMT1": float((i * 37) % 50000),
            "default_payment_next_month": default[i],
        }
        for i in range(120)
    ]
    harness = BankingHarness()
    profile = profile_tabular_data("Taiwan Default of Credit Card Clients UCI 350", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}

    f11 = findings["BNK-FIND-11"]
    assert f11.severity == "warning"
    affected = set(f11.affected_columns)
    assert {"EDUCATION", "MARRIAGE", "PAY_0"} <= affected
    assert "SEX" not in affected  # {1,2} is fully documented; no false positives

    codes = f11.metric_value["undocumented_codes"]
    assert set(codes["EDUCATION"]) == {0, 5, 6}  # code 4 ('others') is documented and adjacent to the core span
    assert set(codes["MARRIAGE"]) == {0}
    assert set(codes["PAY_0"]) == {-2, -1}
    assert "undocumented" in f11.title.lower()


def test_26_moderate_missingness_string_na_monthly_income() -> None:
    """GMSC quirk: MonthlyIncome 20% 'NA' sits in the 5-50% moderate band that
    BNK-GATE-04's 50% blocker ignores — the thin-file screen must surface it,
    and the numeric engines must tolerate the string-NA cells."""
    rows = [
        {
            "SeriousDlqin2yrs": 1 if i % 12 == 0 else 0,
            "RevolvingUtilizationOfUnsecuredLines": round(0.05 + (i % 30) * 0.03, 4),
            "age": 30 + (i % 40),
            "DebtRatio": 0.1,
            "MonthlyIncome": "NA" if i % 5 == 0 else 3000.0 + 10.0 * i,  # 24/120 = 20%
            "NumberOfDependents": "NA" if i % 20 == 0 else i % 5,  # 6/120 = 5%
            "NumberOfTimes90DaysLate": 0,
        }
        for i in range(120)
    ]
    harness = BankingHarness()
    profile = profile_tabular_data("Give Me Some Credit Kaggle 2011 cs-training mimic", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}

    f12 = findings["BNK-FIND-12"]
    assert f12.severity == "warning"
    assert f12.affected_columns[0] == "MonthlyIncome"
    by_col = {m["column"]: m for m in f12.metric_value["columns"]}
    assert by_col["MonthlyIncome"]["missing_share"] == 0.2
    assert by_col["MonthlyIncome"]["string_na_in_sample"] == 24
    assert "NumberOfDependents" in by_col
    assert "thin-file" in f12.title or "Thin-File" in f12.title

    # The 50% bureau blocker still passes (20% < 50%) — the quirk is that this
    # used to be the ONLY missingness voice on the banking route.
    assert gates["BNK-GATE-04"].passed is True

    # String-NA tolerance: the WoE/IV and PTI engines still run on the column,
    # holding the NA cells in an explicit missing bin rather than crashing.
    assert "BNK-FIND-01" in findings
    assert "BNK-FIND-02" in findings


# ---------------------------------------------------------------------------
# Round-7 tests (banking-agent-r7, wave 2 P1.11): banking blind-spot findings
# ---------------------------------------------------------------------------


def _paysim_style_rows(encoded: bool = True) -> list[dict[str, Any]]:
    """18 PaySim-style mobile-money transactions; fraud drains the origin balance.

    With ``encoded=True`` the simulator signature is present: on isFraud=1 rows
    amount == oldbalanceOrg and newbalanceOrig == 0. With ``encoded=False`` the
    fraud rows leave realistic residual balances (negative control).
    """
    rows: list[dict[str, Any]] = []
    for i in range(18):
        fraud = i % 6 == 0
        amt = round(1000.0 + 350.0 * i, 2)
        if fraud:
            if encoded:
                old_org, new_org = amt, 0.0
            else:
                old_org, new_org = amt + 900.0, 900.0
            rows.append(
                {
                    "step": 1 + i,
                    "type": "TRANSFER",
                    "amount": amt,
                    "nameOrig": f"C{i:04d}",
                    "oldbalanceOrg": old_org,
                    "newbalanceOrig": new_org,
                    "nameDest": f"M{i:04d}",
                    "oldbalanceDest": 0.0,
                    "newbalanceDest": amt,
                    "isFraud": 1,
                }
            )
        else:
            old_org = amt + 900.0
            rows.append(
                {
                    "step": 1 + i,
                    "type": "PAYMENT",
                    "amount": amt,
                    "nameOrig": f"C{i:04d}",
                    "oldbalanceOrg": old_org,
                    "newbalanceOrig": 900.0,
                    "nameDest": f"M{i:04d}",
                    "oldbalanceDest": 0.0,
                    "newbalanceDest": amt,
                    "isFraud": 0,
                }
            )
    return rows


def test_27_paysim_balance_encoded_label_leakage() -> None:
    """PaySim-class leakage (L07 F8/F18): the simulator writes fraud as a
    full-balance drain, so amount == oldbalanceOrg / newbalanceOrig == 0 encode
    the label — BNK-FIND-13 must fire with the ablation evidence."""
    harness = BankingHarness()
    rows = _paysim_style_rows(encoded=True)
    profile = profile_tabular_data("PaySim mobile money synthetic Kaggle mimic", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}

    f13 = findings["BNK-FIND-13"]
    assert f13.severity == "critical"
    assert f13.metric_name == "near_perfect_separation"
    assert "paysim_balance_encoded_label" in f13.metric_value["trigger"]
    assert f13.metric_value["event_share_amount_eq_oldbalanceorg"] == 1.0
    assert f13.metric_value["event_share_newbalanceorig_zero"] == 1.0
    assert f13.metric_value["nonevent_share_newbalanceorig_zero"] == 0.0
    assert {"amount", "oldbalanceOrg", "newbalanceOrig"} <= set(f13.affected_columns)

    interp = f13.interpretation
    assert "balance features encode the label in PaySim-style simulators" in interp
    assert "reported AUC-PR 0.9997 -> 0.386 after removal (single ablation, UNVERIFIED general result)" in interp
    assert "drop or time-mask balance-delta features" in interp
    assert "near-perfect separation on fraud is a leakage smell, not skill" in interp

    # Negative control: realistic residual balances on fraud rows -> no encoding.
    rows_clean = _paysim_style_rows(encoded=False)
    profile_clean = profile_tabular_data("PaySim realistic balances control", rows_clean)
    findings_clean = {f.finding_id: f for f in harness.compute_real_data_findings(profile_clean, sample_rows=rows_clean)}
    f13c = findings_clean.get("BNK-FIND-13")
    assert f13c is None or "paysim_balance_encoded_label" not in f13c.metric_value["trigger"]


def test_28_near_perfect_separation_warning() -> None:
    """Generic near-perfect-separation screen: a single feature with event
    separation (KS) ~1.0 must raise the 'too good to be true — leakage review'
    warning (Wynants BMJ 2020 basis), independent of any PaySim signature."""
    harness = BankingHarness()
    rows = [
        {
            "customer_id": f"K{i:03d}",
            "bureau_score": 550 + 8 * i if i < 8 else 701 + 6 * (i - 8),
            "loan_amount": 5000.0 + 100.0 * i,
            "dti": 0.40 - 0.01 * i,
            "is_default": 1 if i < 8 else 0,
        }
        for i in range(20)
    ]
    profile = profile_tabular_data("suspiciously perfect scorecard sample", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}

    f13 = findings["BNK-FIND-13"]
    assert f13.severity == "warning"
    assert f13.metric_value["trigger"] == ["near_perfect_separation"]
    assert f13.metric_value["best_single_feature_separation_ks"] == 1.0
    assert f13.metric_value["separation_feature"] == "bureau_score"
    assert "too good to be true - leakage review (Wynants BMJ 2020 basis" in f13.interpretation
    assert "PaySim" not in f13.interpretation
    assert "Wynants" in f13.recommended_action

    # Negative control: overlapping feature distributions never trip the screen.
    rows_overlap = [
        {
            "customer_id": f"O{i:03d}",
            "bureau_score": 620 + 9 * i,
            "loan_amount": 4000.0 + 120.0 * i,
            "is_default": 1 if i in (3, 9, 15) else 0,
        }
        for i in range(20)
    ]
    profile_overlap = profile_tabular_data("overlapping scorecard sample", rows_overlap)
    findings_overlap = {f.finding_id: f for f in harness.compute_real_data_findings(profile_overlap, sample_rows=rows_overlap)}
    f13o = findings_overlap.get("BNK-FIND-13")
    assert f13o is None


def test_29_selection_bias_accepted_only_population() -> None:
    """Accepted-only population (L07 F15): an application-outcome column that is
    single-class accepted alongside a default target must fire BNK-FIND-14 —
    reject inference does NOT reliably fix this (Ehrhardt 2021; arXiv 2606.18479)."""
    harness = BankingHarness()
    rows = [
        {
            "application_id": f"A{i:03d}",
            "application_outcome": "accepted",
            "fico_score": 640 + 6 * i,
            "loan_amount": 9000.0 + 300.0 * i,
            "is_default": 1 if i % 5 == 0 else 0,
        }
        for i in range(16)
    ]
    profile = profile_tabular_data("LendingClub accepted loans 2007-2018 mimic", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}

    f14 = findings["BNK-FIND-14"]
    assert f14.severity == "warning"
    assert f14.metric_name == "selection_bias_accepted_only"
    assert f14.metric_value["decision_column"] == "application_outcome"
    assert f14.metric_value["sole_outcome_class"] == "accepted"
    assert "application_outcome" in f14.affected_columns
    interp = f14.interpretation
    assert (
        "accepted-only sample: reject inference does NOT reliably fix this "
        "(Ehrhardt 2021; arXiv 2606.18479)" in interp
    )
    assert "through-the-door population differs" in interp
    assert "reject inference" in f14.recommended_action
    assert "Ehrhardt" in f14.recommended_action

    # Negative control: a through-the-door sample (accepted AND rejected rows
    # present) is not selection-biased.
    rows_td = [
        {
            "application_id": f"T{i:03d}",
            "application_outcome": "accepted" if i % 2 else "rejected",
            "fico_score": 640 + 6 * i,
            "loan_amount": 9000.0 + 300.0 * i,
            "is_default": 1 if i % 5 == 0 else 0,
        }
        for i in range(16)
    ]
    profile_td = profile_tabular_data("through the door applications", rows_td)
    findings_td = {f.finding_id: f for f in harness.compute_real_data_findings(profile_td, sample_rows=rows_td)}
    assert findings_td.get("BNK-FIND-14") is None


def test_30_gmsc_96_98_sentinel_pair_on_past_due_counts() -> None:
    """GMSC/Taiwan sentinel family (L07 F14): 96 AND 98 both present on a
    past-due/delinquency count column is the named sentinel pair — including
    spellings without the legacy 'number' prefix; real DPD day-measures with
    plausible 96/98 day counts must NOT trip the pair rule."""
    harness = BankingHarness()
    rows = [
        {
            "SeriousDlqin2yrs": 1 if i % 12 == 0 else 0,
            "RevolvingUtilizationOfUnsecuredLines": round(0.05 + (i % 20) * 0.04, 4),
            "age": 30 + (i % 35),
            "DebtRatio": 0.1 + 0.01 * (i % 9),
            "MonthlyIncome": 2500.0 + 30.0 * i,
            "NumberOfTimes90DaysLate": 0 if i % 10 else (96 if i % 20 else 98),
            "times_past_due_90d": 0 if i % 7 else (98 if i % 14 else 96),
            "NumberOfDependents": i % 4,
        }
        for i in range(60)
    ]
    profile = profile_tabular_data("Give Me Some Credit Kaggle 2011 cs-training mimic", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}

    f07 = findings["BNK-FIND-07"]
    assert f07 is not None
    assert {"NumberOfTimes90DaysLate", "times_past_due_90d"} <= set(f07.affected_columns)
    pair_issues = [s for s in f07.metric_value["issues"] if "96/98 sentinel pair both present" in s]
    assert len(pair_issues) == 2
    assert any("NumberOfTimes90DaysLate" in s for s in pair_issues)
    assert any("times_past_due_90d" in s for s in pair_issues)

    # Negative control: a real days-past-due MEASURE can legitimately carry
    # 96/98 day values — the pair rule must stay silent on it.
    rows_dpd = [
        {
            "loan_id": f"L{i:03d}",
            "days_past_due": 96 if i % 15 == 0 else (98 if i % 16 == 0 else float(i % 90)),
            "fico_score": 620 + i,
            "is_default": 1 if i % 10 == 0 else 0,
        }
        for i in range(40)
    ]
    profile_dpd = profile_tabular_data("real dpd measure tape", rows_dpd)
    findings_dpd = {f.finding_id: f for f in harness.compute_real_data_findings(profile_dpd, sample_rows=rows_dpd)}
    f07d = findings_dpd.get("BNK-FIND-07")
    assert f07d is None or "days_past_due" not in f07d.affected_columns


def test_31_undocumented_category_codes_cite_lane_f14() -> None:
    """Undocumented category codes (L07 F14): EDUCATION/MARRIAGE/PAY-style columns
    with codes outside the documented 1-based range (0, 4/5/6, -2) fire
    BNK-FIND-11, which now cites the round-7 banking lane F14 basis."""
    edu = [1] * 59 + [2] * 45 + [3] * 12 + [4] * 1 + [5] * 1 + [6] * 1 + [0] * 1
    marriage = [1] * 60 + [2] * 45 + [3] * 13 + [0] * 2
    pay0 = [-2] * 12 + [-1] * 22 + [0] * 55 + [1] * 20 + [2] * 11
    default = [1] * 26 + [0] * 94
    assert len(edu) == len(marriage) == len(pay0) == len(default) == 120
    rows = [
        {
            "LIMIT_BAL": 10000.0 + 1000.0 * (i % 50),
            "SEX": 1 + (i % 2),
            "EDUCATION": edu[i],
            "MARRIAGE": marriage[i],
            "AGE": 21 + (i % 40),
            "PAY_0": pay0[i],
            "BILL_AMT1": float((i * 37) % 50000),
            "default_payment_next_month": default[i],
        }
        for i in range(120)
    ]
    harness = BankingHarness()
    profile = profile_tabular_data("Taiwan Default of Credit Card Clients UCI 350", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}

    f11 = findings["BNK-FIND-11"]
    assert f11.severity == "warning"
    assert {"EDUCATION", "MARRIAGE", "PAY_0"} <= set(f11.affected_columns)
    assert set(f11.metric_value["undocumented_codes"]["EDUCATION"]) == {0, 5, 6}
    assert set(f11.metric_value["undocumented_codes"]["MARRIAGE"]) == {0}
    assert set(f11.metric_value["undocumented_codes"]["PAY_0"]) == {-2, -1}
    # Round-7 citation: the finding names its lane-07 F14 evidence basis.
    assert "F14" in f11.interpretation
    assert "Yeh & Lien" in f11.interpretation


def test_32_label_maturity_recent_vintages() -> None:
    """Label maturity (L07 F20): origination/disbursement date + observation-window
    columns mean defaults may not have matured for recent vintages — BNK-FIND-15
    demands vintage analysis instead of trusting recent-vintage event rates."""
    harness = BankingHarness()
    rows = [
        {
            "loan_id": f"V{i:03d}",
            "disbursement_date": f"2025-{(i % 12) + 1:02d}-15",
            "observation_window_months": 12,
            "fico_score": 690 + 2 * i,
            "loan_amount": 12000.0 + 500.0 * i,
            "is_default": 1 if i % 6 == 0 else 0,
        }
        for i in range(14)
    ]
    profile = profile_tabular_data("recent vintage originations tape", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}

    f15 = findings["BNK-FIND-15"]
    assert f15.severity == "warning"
    assert f15.metric_name == "label_maturity"
    assert f15.metric_value["origination_date_column"] == "disbursement_date"
    assert f15.metric_value["observation_window_column"] == "observation_window_months"
    assert {"disbursement_date", "observation_window_months"} <= set(f15.affected_columns)
    assert "label maturity: defaults may not have matured for recent vintages - vintage analysis required" in f15.interpretation
    assert "vintage" in f15.recommended_action

    # Negative control: origination date without an observation-window column
    # is not enough evidence for the maturity warning.
    rows_nowin = [{k: v for k, v in r.items() if k != "observation_window_months"} for r in rows]
    profile_nowin = profile_tabular_data("originations without window column", rows_nowin)
    findings_nowin = {f.finding_id: f for f in harness.compute_real_data_findings(profile_nowin, sample_rows=rows_nowin)}
    assert findings_nowin.get("BNK-FIND-15") is None


def test_33_model_tier_hint_ss1_23() -> None:
    """Model-tier hint (L07 F10, PRA SS1/23): every banking run emits an insight
    finding whose metric_value carries the tiering prose — materiality (exposure
    sums), complexity, uncertainty (event counts) — never framed as a
    regulator-mandated numeric threshold."""
    harness = BankingHarness()
    rows = [
        {
            "obligor_id": f"OBL-{i:03d}",
            "sector": "retail_trade" if i % 2 else "manufacturing",
            "pd_1yr": 0.02 + 0.01 * (i % 5),
            "ead_drawn": 2_500_000.0 + 100_000.0 * i,
            "npl_default_flag": 1 if i % 12 == 0 else 0,
        }
        for i in range(24)
    ]
    profile = profile_tabular_data("IFRS 9 ECL enterprise wholesale portfolio", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}

    f16 = findings["BNK-FIND-16"]
    assert f16.severity == "insight"
    assert f16.metric_name == "model_tier_hint"
    mv = f16.metric_value
    assert set(mv) >= {"materiality", "complexity", "uncertainty", "tier_hint", "basis"}
    assert "SS1/23" in mv["basis"]
    assert "not regulator-mandated thresholds" in mv["basis"]
    assert "ead_drawn" in mv["materiality"]
    assert "2 observed events" in mv["uncertainty"]  # 24 rows, event every 12th row
    assert "sparse event count" in mv["uncertainty"]
    assert "HIGHER" in mv["tier_hint"]
    assert "PRA SS1/23" in f16.interpretation
    assert "ead_drawn" in f16.affected_columns

    # The hint rides on every banking run (report-contract field), including
    # tiny clean samples.
    rows_small = [
        {"credit_amount": 1500.0 + 137.0 * i, "duration_months": 10 + i, "class": 1 if i >= 8 else 2}
        for i in range(12)
    ]
    profile_small = profile_tabular_data("german credit small", rows_small)
    findings_small = {f.finding_id: f for f in harness.compute_real_data_findings(profile_small, sample_rows=rows_small)}
    assert findings_small["BNK-FIND-16"].metric_name == "model_tier_hint"


def test_34_playbook_and_gate_regulatory_fact_fixes() -> None:
    """Master-report section-3 fact-fixes land in the banking playbook and gate
    text: SR 11-7 only ever appears as superseded; PSI bands are labeled
    Lewis-1994 convention with n/bins/chi-square reporting; CFPB circulars are
    cited as withdrawn with the Reg B 1002.9 duty surviving; four-fifths is an
    EEOC employment-law screening convention (UGESP), never a lending legal
    threshold; IV > 0.5 is a community convention, not one of Siddiqi's bands."""
    repo_root = Path(__file__).resolve().parents[1]
    playbooks_text = (repo_root / "services" / "banking_harness" / "playbooks.py").read_text(encoding="utf-8")
    harness_text = (repo_root / "services" / "banking_harness" / "harness.py").read_text(encoding="utf-8")

    # SR 11-7: superseded only — never presented as the operative guidance.
    assert "Basel/SR 11-7" not in playbooks_text
    assert "SR 11-7 PSI" not in playbooks_text
    for line in playbooks_text.splitlines():
        if "SR 11-7" in line:
            assert "supersede" in line.lower(), f"stale SR 11-7 claim: {line.strip()}"

    # PSI: conventional bands (Lewis 1994; Siddiqi 'rules of thumb, not
    # definitive') with n + bin count + chi-square-scaled p reporting.
    assert "Lewis 1994" in playbooks_text
    assert "rules of thumb, not definitive" in playbooks_text
    assert "chi-square-scaled p-value" in playbooks_text
    assert "chi-square-scaled homogeneity p-value" in harness_text

    # CFPB circulars: withdrawn 2025-05-12; the Reg B 1002.9 duty remains.
    assert "withdrawn 2025-05-12" in playbooks_text
    assert "withdrawn 2025-05-12" in harness_text
    assert "specific-reasons duty remains" in playbooks_text
    assert "specific-reasons duty " in harness_text or "specific-reasons duty remains" in harness_text
    assert "1002.9(b)(2)" in playbooks_text
    assert "1002.9" in harness_text

    # Four-fifths: EEOC employment-law screening convention (UGESP), not a
    # lending legal threshold; Reg B effects test removed 2026-07-21; counts +
    # significance, never ratio-only pass/fail; jurisdiction note.
    assert "EEOC employment-law screening convention" in playbooks_text
    assert "EEOC employment-law screening convention" in harness_text
    assert "UGESP" in playbooks_text
    assert "UGESP" in harness_text
    assert "2026-07-21" in playbooks_text
    assert "2026-07-21" in harness_text
    assert "never a ratio-only pass/fail" in playbooks_text
    assert "never ratio-only pass/fail" in harness_text
    assert "US-ECOA" in playbooks_text  # jurisdiction note
    assert "four-fifths rule, AIR < 0.80 flags" not in playbooks_text
    # The AIR gate reports counts alongside the ratio, not the bare ratio.
    assert '"group_counts"' in harness_text

    # IV > 0.5: community convention, not in Siddiqi's bands — investigate for
    # leakage, never auto-reject.
    assert "community convention" in playbooks_text
    assert "community convention" in harness_text
    assert "not in Siddiqi's bands" in playbooks_text
    assert "never auto-reject" in playbooks_text
    assert "never auto-reject" in harness_text or "investigate for leakage, never auto-reject" in harness_text
    assert "Basel scorecard IV bounds" not in harness_text  # old mis-attribution removed
