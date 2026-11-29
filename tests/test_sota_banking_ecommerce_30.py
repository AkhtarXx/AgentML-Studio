"""SOTA 30-Dataset Benchmark Suite for Banking (15 datasets) and E-Commerce (15 datasets)."""

from __future__ import annotations

from typing import Any

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.banking_harness.harness import BankingHarness
from services.banking_harness.playbooks import SUB_DOMAINS as BANKING_SUB_DOMAINS
from services.ecommerce_harness.harness import EcommerceHarness
from services.ecommerce_harness.playbooks import SUB_DOMAINS as ECOMMERCE_SUB_DOMAINS
from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest


def _make_entry(
    dataset_name: str,
    industry: IndustryType,
    sub_domain: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "name": dataset_name,
        "dataset_name": dataset_name,
        "industry": industry,
        "expected_industry": industry,
        "sub_domain": sub_domain,
        "expected_sub_domain": sub_domain,
        "rows": rows,
        "sample_rows": rows,
    }


BANKING_SOTA_DATASETS: list[dict[str, Any]] = [
    # 1) Amex Credit Default
    _make_entry(
        dataset_name="sota_bnk_01_amex_credit_default",
        industry=IndustryType.BANKING,
        sub_domain="credit_risk_and_default",
        rows=[
            {"customer_ID": "AMX01", "S_2": "2025-01-31", "P_2": 0.88, "D_39": 0.01, "B_1": 0.14, "S_3": 0.12, "target": 0},
            {"customer_ID": "AMX01", "S_2": "2025-02-28", "P_2": 0.84, "D_39": 0.02, "B_1": 0.19, "S_3": 0.14, "target": 0},
            {"customer_ID": "AMX02", "S_2": "2025-02-28", "P_2": 0.21, "D_39": 0.92, "B_1": 0.95, "S_3": 0.68, "target": 1},
            {"customer_ID": "AMX03", "S_2": "2025-02-28", "P_2": 0.18, "D_39": 0.89, "B_1": 0.91, "S_3": 0.74, "target": 1},
        ],
    ),
    # 2) Home Credit Default Risk
    _make_entry(
        dataset_name="sota_bnk_02_home_credit_default_risk",
        industry=IndustryType.BANKING,
        sub_domain="credit_risk_and_default",
        rows=[
            {"SK_ID_CURR": 1001, "AMT_CREDIT": 450000.0, "AMT_ANNUITY": 45000.0, "AMT_INCOME_TOTAL": 90000.0, "EXT_SOURCE_1": 0.21, "DAYS_BIRTH": -12000, "TARGET": 1},
            {"SK_ID_CURR": 1002, "AMT_CREDIT": 220000.0, "AMT_ANNUITY": 15000.0, "AMT_INCOME_TOTAL": 110000.0, "EXT_SOURCE_1": 0.76, "DAYS_BIRTH": -16000, "TARGET": 0},
            {"SK_ID_CURR": 1003, "AMT_CREDIT": 310000.0, "AMT_ANNUITY": 18000.0, "AMT_INCOME_TOTAL": 105000.0, "EXT_SOURCE_1": 0.69, "DAYS_BIRTH": -14200, "TARGET": 0},
            {"SK_ID_CURR": 1004, "AMT_CREDIT": 520000.0, "AMT_ANNUITY": 52000.0, "AMT_INCOME_TOTAL": 95000.0, "EXT_SOURCE_1": 0.14, "DAYS_BIRTH": -11100, "TARGET": 1},
        ],
    ),
    # 3) IEEE-CIS Card Fraud
    _make_entry(
        dataset_name="sota_bnk_03_ieee_cis_card_fraud",
        industry=IndustryType.BANKING,
        sub_domain="transaction_fraud_and_aml",
        rows=[
            {"TransactionID": 3001, "TransactionDT": 86400, "TransactionAmt": 49.99, "ProductCD": "W", "card1": 13926, "addr1": 315, "C1": 1.0, "D1": 14.0, "isFraud": 0},
            {"TransactionID": 3002, "TransactionDT": 86450, "TransactionAmt": 75.00, "ProductCD": "W", "card1": 13926, "addr1": 315, "C1": 2.0, "D1": 14.0, "isFraud": 0},
            {"TransactionID": 3003, "TransactionDT": 86490, "TransactionAmt": 9450.00, "ProductCD": "H", "card1": 13926, "addr1": 315, "C1": 6.0, "D1": 0.0, "isFraud": 1},
            {"TransactionID": 3004, "TransactionDT": 86600, "TransactionAmt": 32.50, "ProductCD": "C", "card1": 4500, "addr1": 204, "C1": 1.0, "D1": 30.0, "isFraud": 0},
        ],
    ),
    # 4) LendingClub P2P Loans
    _make_entry(
        dataset_name="sota_bnk_04_lendingclub_p2p_loans",
        industry=IndustryType.BANKING,
        sub_domain="credit_risk_and_default",
        rows=[
            {"loan_amnt": 15000.0, "int_rate": 12.5, "installment": 490.0, "grade": "B", "dti": 18.2, "fico_range_low": 710, "recoveries": 0.0, "loan_status": 0},
            {"loan_amnt": 28000.0, "int_rate": 22.9, "installment": 980.0, "grade": "E", "dti": 44.5, "fico_range_low": 620, "recoveries": 1450.0, "loan_status": 1},
            {"loan_amnt": 10000.0, "int_rate": 9.8, "installment": 320.0, "grade": "A", "dti": 14.0, "fico_range_low": 755, "recoveries": 0.0, "loan_status": 0},
            {"loan_amnt": 24000.0, "int_rate": 19.4, "installment": 860.0, "grade": "D", "dti": 41.8, "fico_range_low": 635, "recoveries": 900.0, "loan_status": 1},
        ],
    ),
    # 5) German Credit Statlog
    _make_entry(
        dataset_name="sota_bnk_05_german_credit_statlog",
        industry=IndustryType.BANKING,
        sub_domain="credit_risk_and_default",
        rows=[
            {"checking_status": "<0", "duration_months": 24, "credit_history": "critical", "credit_amount": 4500.0, "savings_status": "<100", "installment_rate": 4, "credit_risk": 1},
            {"checking_status": ">=200", "duration_months": 12, "credit_history": "existing_paid", "credit_amount": 1800.0, "savings_status": ">=1000", "installment_rate": 2, "credit_risk": 0},
            {"checking_status": "0<=X<200", "duration_months": 36, "credit_history": "delayed", "credit_amount": 8200.0, "savings_status": "<100", "installment_rate": 4, "credit_risk": 1},
            {"checking_status": "no_checking", "duration_months": 18, "credit_history": "existing_paid", "credit_amount": 2500.0, "savings_status": "500<=X<1000", "installment_rate": 2, "credit_risk": 0},
        ],
    ),
    # 6) Give Me Some Credit
    _make_entry(
        dataset_name="sota_bnk_06_give_me_some_credit",
        industry=IndustryType.BANKING,
        sub_domain="credit_risk_and_default",
        rows=[
            {"RevolvingUtilizationOfUnsecuredLines": 0.94, "age": 38, "NumberOfTime30_59DaysPastDueNotWorse": 2, "DebtRatio": 0.52, "MonthlyIncome": 4200.0, "NumberOfTimes90DaysLate": 1, "SeriousDlqin2yrs": 1},
            {"RevolvingUtilizationOfUnsecuredLines": 0.15, "age": 52, "NumberOfTime30_59DaysPastDueNotWorse": 0, "DebtRatio": 0.24, "MonthlyIncome": 8500.0, "NumberOfTimes90DaysLate": 0, "SeriousDlqin2yrs": 0},
            {"RevolvingUtilizationOfUnsecuredLines": 0.89, "age": 41, "NumberOfTime30_59DaysPastDueNotWorse": 3, "DebtRatio": 0.48, "MonthlyIncome": 3800.0, "NumberOfTimes90DaysLate": 2, "SeriousDlqin2yrs": 1},
            {"RevolvingUtilizationOfUnsecuredLines": 0.22, "age": 60, "NumberOfTime30_59DaysPastDueNotWorse": 0, "DebtRatio": 0.19, "MonthlyIncome": 9100.0, "NumberOfTimes90DaysLate": 0, "SeriousDlqin2yrs": 0},
        ],
    ),
    # 7) Taiwan Credit Card Default
    _make_entry(
        dataset_name="sota_bnk_07_taiwan_credit_card_default",
        industry=IndustryType.BANKING,
        sub_domain="credit_risk_and_default",
        rows=[
            {"LIMIT_BAL": 50000.0, "PAY_0": 2, "PAY_2": 2, "BILL_AMT1": 47500.0, "BILL_AMT2": 46000.0, "PAY_AMT1": 1000.0, "default_payment_next_month": 1},
            {"LIMIT_BAL": 200000.0, "PAY_0": 0, "PAY_2": 0, "BILL_AMT1": 24000.0, "BILL_AMT2": 22000.0, "PAY_AMT1": 5000.0, "default_payment_next_month": 0},
            {"LIMIT_BAL": 80000.0, "PAY_0": 3, "PAY_2": 2, "BILL_AMT1": 76000.0, "BILL_AMT2": 74000.0, "PAY_AMT1": 0.0, "default_payment_next_month": 1},
            {"LIMIT_BAL": 150000.0, "PAY_0": -1, "PAY_2": -1, "BILL_AMT1": 12000.0, "BILL_AMT2": 10000.0, "PAY_AMT1": 12000.0, "default_payment_next_month": 0},
        ],
    ),
    # 8) European Cardholder PCA Fraud
    _make_entry(
        dataset_name="sota_bnk_08_european_cardholder_pca_fraud",
        industry=IndustryType.BANKING,
        sub_domain="transaction_fraud_and_aml",
        rows=[
            {"Time": 406.0, "V1": -2.31, "V2": 1.95, "V3": -1.61, "V4": 3.99, "V14": -4.29, "V17": -2.83, "Amount": 0.00, "Class": 1},
            {"Time": 472.0, "V1": -3.04, "V2": -3.15, "V3": 1.08, "V4": 2.28, "V14": -1.69, "V17": 0.59, "Amount": 529.00, "Class": 1},
            {"Time": 480.0, "V1": 1.19, "V2": 0.26, "V3": 0.16, "V4": 0.45, "V14": -0.14, "V17": -0.06, "Amount": 26.90, "Class": 0},
            {"Time": 510.0, "V1": 1.02, "V2": -0.12, "V3": 0.44, "V4": 0.11, "V14": 0.08, "V17": 0.03, "Amount": 14.50, "Class": 0},
        ],
    ),
    # 9) SWIFT Wire AML & Structuring
    _make_entry(
        dataset_name="sota_bnk_09_swift_wire_aml_structuring",
        industry=IndustryType.BANKING,
        sub_domain="transaction_fraud_and_aml",
        rows=[
            {"wire_id": "W101", "remitter_bic": "CHASUS33", "beneficiary_bic": "OFFSHORE1", "jurisdiction_risk_score": 0.92, "wire_amount_usd": 9850.0, "pep_flag": 1, "sar_filed": 1, "structuring_alert": 1},
            {"wire_id": "W102", "remitter_bic": "CHASUS33", "beneficiary_bic": "OFFSHORE1", "jurisdiction_risk_score": 0.92, "wire_amount_usd": 9920.0, "pep_flag": 1, "sar_filed": 1, "structuring_alert": 1},
            {"wire_id": "W103", "remitter_bic": "CITIUS33", "beneficiary_bic": "DEUTDEFF", "jurisdiction_risk_score": 0.12, "wire_amount_usd": 25000.0, "pep_flag": 0, "sar_filed": 0, "structuring_alert": 0},
            {"wire_id": "W104", "remitter_bic": "BOFAUS3N", "beneficiary_bic": "BARCGB22", "jurisdiction_risk_score": 0.15, "wire_amount_usd": 42000.0, "pep_flag": 0, "sar_filed": 0, "structuring_alert": 0},
        ],
    ),
    # 10) Basel III Corporate Loan Book
    _make_entry(
        dataset_name="sota_bnk_10_basel_iii_corporate_loan_book",
        industry=IndustryType.BANKING,
        sub_domain="credit_risk_and_default",
        rows=[
            {"obligor_id": "OBL-1", "internal_rating": "BB-", "pd_1yr": 0.035, "lgd_downturn": 0.45, "ead_drawn": 5000000.0, "undrawn_commitment": 1000000.0, "rwa": 4200000.0, "ifrs9_stage": 2},
            {"obligor_id": "OBL-2", "internal_rating": "A+", "pd_1yr": 0.002, "lgd_downturn": 0.35, "ead_drawn": 12000000.0, "undrawn_commitment": 8000000.0, "rwa": 3600000.0, "ifrs9_stage": 1},
            {"obligor_id": "OBL-3", "internal_rating": "CCC", "pd_1yr": 0.180, "lgd_downturn": 0.60, "ead_drawn": 3500000.0, "undrawn_commitment": 200000.0, "rwa": 5100000.0, "ifrs9_stage": 3},
            {"obligor_id": "OBL-4", "internal_rating": "BBB", "pd_1yr": 0.008, "lgd_downturn": 0.40, "ead_drawn": 8000000.0, "undrawn_commitment": 4000000.0, "rwa": 4800000.0, "ifrs9_stage": 1},
        ],
    ),
    # 11) Mortgage MBS Prepayment
    _make_entry(
        dataset_name="sota_bnk_11_mortgage_mbs_prepayment",
        industry=IndustryType.BANKING,
        sub_domain="loan_portfolio_and_deposits",
        rows=[
            {"loan_seq_num": "MBS-01", "orig_upb": 400000.0, "curr_upb": 365000.0, "orig_interest_rate": 6.75, "ltv": 80.0, "cltv": 85.0, "fico_orig": 745, "prepayment_penalty_flag": 0, "zero_bal_code": 1},
            {"loan_seq_num": "MBS-02", "orig_upb": 320000.0, "curr_upb": 310000.0, "orig_interest_rate": 3.25, "ltv": 75.0, "cltv": 75.0, "fico_orig": 780, "prepayment_penalty_flag": 0, "zero_bal_code": 0},
            {"loan_seq_num": "MBS-03", "orig_upb": 450000.0, "curr_upb": 435000.0, "orig_interest_rate": 7.10, "ltv": 92.0, "cltv": 95.0, "fico_orig": 690, "prepayment_penalty_flag": 0, "zero_bal_code": 1},
            {"loan_seq_num": "MBS-04", "orig_upb": 280000.0, "curr_upb": 260000.0, "orig_interest_rate": 3.50, "ltv": 70.0, "cltv": 70.0, "fico_orig": 765, "prepayment_penalty_flag": 1, "zero_bal_code": 0},
        ],
    ),
    # 12) Retail CASA Deposit Churn & NIM
    _make_entry(
        dataset_name="sota_bnk_12_retail_casa_deposit_churn_nim",
        industry=IndustryType.BANKING,
        sub_domain="loan_portfolio_and_deposits",
        rows=[
            {"account_id": "CASA-1", "casa_balance": 12000.0, "term_deposit_balance": 0.0, "net_interest_margin_bps": 340, "rate_sensitivity_beta": 0.78, "outflow_30d_pct": 88.0, "deposit_churn_flag": 1},
            {"account_id": "CASA-2", "casa_balance": 85000.0, "term_deposit_balance": 50000.0, "net_interest_margin_bps": 290, "rate_sensitivity_beta": 0.25, "outflow_30d_pct": 5.0, "deposit_churn_flag": 0},
            {"account_id": "CASA-3", "casa_balance": 8500.0, "term_deposit_balance": 0.0, "net_interest_margin_bps": 355, "rate_sensitivity_beta": 0.85, "outflow_30d_pct": 92.0, "deposit_churn_flag": 1},
            {"account_id": "CASA-4", "casa_balance": 64000.0, "term_deposit_balance": 40000.0, "net_interest_margin_bps": 310, "rate_sensitivity_beta": 0.30, "outflow_30d_pct": 8.0, "deposit_churn_flag": 0},
        ],
    ),
    # 13) Auto Loan Collateral Repossession
    _make_entry(
        dataset_name="sota_bnk_13_auto_loan_collateral_repossession",
        industry=IndustryType.BANKING,
        sub_domain="loan_portfolio_and_deposits",
        rows=[
            {"loan_id": "AUTO-1", "vin_hash": "vh1", "vehicle_book_value": 22000.0, "ltv_pct": 118.0, "days_past_due": 105, "repo_date": "2025-02-10", "auction_proceeds": 14500.0, "charged_off": 1},
            {"loan_id": "AUTO-2", "vin_hash": "vh2", "vehicle_book_value": 31000.0, "ltv_pct": 78.0, "days_past_due": 0, "repo_date": None, "auction_proceeds": 0.0, "charged_off": 0},
            {"loan_id": "AUTO-3", "vin_hash": "vh3", "vehicle_book_value": 18500.0, "ltv_pct": 112.0, "days_past_due": 95, "repo_date": "2025-02-18", "auction_proceeds": 11200.0, "charged_off": 1},
            {"loan_id": "AUTO-4", "vin_hash": "vh4", "vehicle_book_value": 27000.0, "ltv_pct": 74.0, "days_past_due": 0, "repo_date": None, "auction_proceeds": 0.0, "charged_off": 0},
        ],
    ),
    # 14) PaySim Mobile Money Fraud
    _make_entry(
        dataset_name="sota_bnk_14_paysim_mobile_money_fraud",
        industry=IndustryType.BANKING,
        sub_domain="transaction_fraud_and_aml",
        rows=[
            {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1231006815", "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0, "nameDest": "C1666544295", "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "isFraud": 1},
            {"step": 1, "type": "CASH_OUT", "amount": 181.0, "nameOrig": "C840083671", "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0, "nameDest": "C38997010", "oldbalanceDest": 21182.0, "newbalanceDest": 0.0, "isFraud": 1},
            {"step": 2, "type": "PAYMENT", "amount": 9839.64, "nameOrig": "C1231006815", "oldbalanceOrg": 170136.0, "newbalanceOrig": 160296.36, "nameDest": "M1979787155", "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "isFraud": 0},
            {"step": 2, "type": "PAYMENT", "amount": 1864.28, "nameOrig": "C1666544295", "oldbalanceOrg": 21249.0, "newbalanceOrig": 19384.72, "nameDest": "M2044282225", "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "isFraud": 0},
        ],
    ),
    # 15) Commercial SME Overdraft & NPL
    _make_entry(
        dataset_name="sota_bnk_15_commercial_sme_overdraft_npl",
        industry=IndustryType.BANKING,
        sub_domain="credit_risk_and_default",
        rows=[
            {"sme_customer_id": "SME-01", "overdraft_limit": 250000.0, "drawn_balance": 242000.0, "ebitda_interest_coverage": 0.85, "days_overdrawn": 98, "collateral_haircut_pct": 35.0, "npl_default_flag": 1},
            {"sme_customer_id": "SME-02", "overdraft_limit": 500000.0, "drawn_balance": 120000.0, "ebitda_interest_coverage": 4.20, "days_overdrawn": 0, "collateral_haircut_pct": 15.0, "npl_default_flag": 0},
            {"sme_customer_id": "SME-03", "overdraft_limit": 300000.0, "drawn_balance": 295000.0, "ebitda_interest_coverage": 0.70, "days_overdrawn": 112, "collateral_haircut_pct": 40.0, "npl_default_flag": 1},
            {"sme_customer_id": "SME-04", "overdraft_limit": 400000.0, "drawn_balance": 90000.0, "ebitda_interest_coverage": 3.80, "days_overdrawn": 0, "collateral_haircut_pct": 15.0, "npl_default_flag": 0},
        ],
    ),
]


ECOMMERCE_SOTA_DATASETS: list[dict[str, Any]] = [
    # 16) Olist Marketplace Orders
    _make_entry(
        dataset_name="sota_ecm_01_olist_marketplace_orders",
        industry=IndustryType.ECOMMERCE,
        sub_domain="customer_retention_clv_and_rfm",
        rows=[
            {"order_id": "OL1", "customer_unique_id": "CU1", "order_status": "delivered", "order_purchase_timestamp": "2025-01-01 10:00:00", "order_delivered_customer_date": "2025-01-05 12:00:00", "order_estimated_delivery_date": "2025-01-08 00:00:00", "payment_value": 140.0, "review_score": 5},
            {"order_id": "OL2", "customer_unique_id": "CU1", "order_status": "delivered", "order_purchase_timestamp": "2025-01-12 10:00:00", "order_delivered_customer_date": "2025-01-15 12:00:00", "order_estimated_delivery_date": "2025-01-18 00:00:00", "payment_value": 95.0, "review_score": 5},
            {"order_id": "OL3", "customer_unique_id": "CU2", "order_status": "delivered", "order_purchase_timestamp": "2025-01-03 10:00:00", "order_delivered_customer_date": "2025-01-22 12:00:00", "order_estimated_delivery_date": "2025-01-10 00:00:00", "payment_value": 210.0, "review_score": 1},
            {"order_id": "OL4", "customer_unique_id": "CU3", "order_status": "cancelled", "order_purchase_timestamp": "2025-01-04 10:00:00", "order_delivered_customer_date": None, "order_estimated_delivery_date": "2025-01-12 00:00:00", "payment_value": 85.0, "review_score": 1},
        ],
    ),
    # 17) Instacart Basket Reorder
    _make_entry(
        dataset_name="sota_ecm_02_instacart_basket_reorder",
        industry=IndustryType.ECOMMERCE,
        sub_domain="merchandising_basket_and_conversion_funnel",
        rows=[
            {"order_id": 101, "user_id": 1, "order_number": 4, "order_dow": 2, "order_hour_of_day": 14, "days_since_prior_order": 7, "product_id": 49683, "add_to_cart_order": 1, "reordered": 1},
            {"order_id": 101, "user_id": 1, "order_number": 4, "order_dow": 2, "order_hour_of_day": 14, "days_since_prior_order": 7, "product_id": 13176, "add_to_cart_order": 2, "reordered": 1},
            {"order_id": 102, "user_id": 2, "order_number": 1, "order_dow": 0, "order_hour_of_day": 10, "days_since_prior_order": 30, "product_id": 21137, "add_to_cart_order": 1, "reordered": 0},
            {"order_id": 103, "user_id": 1, "order_number": 5, "order_dow": 3, "order_hour_of_day": 16, "days_since_prior_order": 6, "product_id": 49683, "add_to_cart_order": 1, "reordered": 1},
        ],
    ),
    # 18) H&M Fashion Transactions
    _make_entry(
        dataset_name="sota_ecm_03_hm_fashion_transactions",
        industry=IndustryType.ECOMMERCE,
        sub_domain="merchandising_basket_and_conversion_funnel",
        rows=[
            {"t_dat": "2025-02-01", "customer_id": "HM01", "article_id": "0706016001", "price": 29.99, "sales_channel_id": 2, "product_group_name": "Garment Lower body", "age": 28},
            {"t_dat": "2025-02-04", "customer_id": "HM01", "article_id": "0706016002", "price": 39.99, "sales_channel_id": 2, "product_group_name": "Garment Upper body", "age": 28},
            {"t_dat": "2025-02-05", "customer_id": "HM02", "article_id": "0706016001", "price": 29.99, "sales_channel_id": 1, "product_group_name": "Garment Lower body", "age": 35},
            {"t_dat": "2025-02-07", "customer_id": "HM03", "article_id": "0812345001", "price": 59.99, "sales_channel_id": 2, "product_group_name": "Shoes", "age": 42},
        ],
    ),
    # 19) Google Analytics GStore Revenue
    _make_entry(
        dataset_name="sota_ecm_04_google_analytics_gstore_revenue",
        industry=IndustryType.ECOMMERCE,
        sub_domain="customer_retention_clv_and_rfm",
        rows=[
            {"fullVisitorId": "V101", "visitNumber": 3, "channelGrouping": "Organic Search", "device_browser": "Chrome", "totals_pageviews": 14, "totals_timeOnSite": 420, "totals_transactionRevenue": 128.50},
            {"fullVisitorId": "V101", "visitNumber": 4, "channelGrouping": "Direct", "device_browser": "Chrome", "totals_pageviews": 9, "totals_timeOnSite": 310, "totals_transactionRevenue": 64.00},
            {"fullVisitorId": "V102", "visitNumber": 1, "channelGrouping": "Paid Search", "device_browser": "Safari", "totals_pageviews": 3, "totals_timeOnSite": 45, "totals_transactionRevenue": 0.0},
            {"fullVisitorId": "V103", "visitNumber": 2, "channelGrouping": "Referral", "device_browser": "Firefox", "totals_pageviews": 18, "totals_timeOnSite": 600, "totals_transactionRevenue": 245.00},
        ],
    ),
    # 20) UCI Online Retail II RFM
    _make_entry(
        dataset_name="sota_ecm_05_uci_online_retail_ii_rfm",
        industry=IndustryType.ECOMMERCE,
        sub_domain="customer_retention_clv_and_rfm",
        rows=[
            {"InvoiceNo": "536365", "StockCode": "85123A", "Description": "WHITE HANGING HEART T-LIGHT HOLDER", "Quantity": 6, "InvoiceDate": "2025-01-10 08:26:00", "UnitPrice": 2.55, "CustomerID": "17850", "Country": "United Kingdom"},
            {"InvoiceNo": "536366", "StockCode": "22633", "Description": "HAND WARMER UNION JACK", "Quantity": 6, "InvoiceDate": "2025-01-11 08:28:00", "UnitPrice": 1.85, "CustomerID": "17850", "Country": "United Kingdom"},
            {"InvoiceNo": "536367", "StockCode": "84879", "Description": "ASSORTED COLOUR BIRD ORNAMENT", "Quantity": 32, "InvoiceDate": "2025-01-12 08:34:00", "UnitPrice": 1.69, "CustomerID": "13047", "Country": "United Kingdom"},
            {"InvoiceNo": "536368", "StockCode": "22960", "Description": "JAM MAKING SET WITH JARS", "Quantity": 6, "InvoiceDate": "2025-01-13 08:34:00", "UnitPrice": 4.25, "CustomerID": "13047", "Country": "United Kingdom"},
        ],
    ),
    # 21) Checkout A/B Experiment SRM & CUPED
    _make_entry(
        dataset_name="sota_ecm_06_checkout_ab_experiment_srm_cuped",
        industry=IndustryType.ECOMMERCE,
        sub_domain="experimentation_ab_testing_and_promotions",
        rows=[
            {"experiment_id": "EXP-1", "user_id": "U1", "variant": "control", "pre_exp_gmv_30d": 110.0, "converted": 1, "order_gmv": 85.0, "refund_amount": 0.0},
            {"experiment_id": "EXP-1", "user_id": "U2", "variant": "control", "pre_exp_gmv_30d": 40.0, "converted": 0, "order_gmv": 0.0, "refund_amount": 0.0},
            {"experiment_id": "EXP-1", "user_id": "U3", "variant": "treatment", "pre_exp_gmv_30d": 115.0, "converted": 1, "order_gmv": 125.0, "refund_amount": 15.0},
            {"experiment_id": "EXP-1", "user_id": "U4", "variant": "treatment", "pre_exp_gmv_30d": 90.0, "converted": 1, "order_gmv": 105.0, "refund_amount": 0.0},
        ],
    ),
    # 22) Shopify D2C Subscription Cohort
    _make_entry(
        dataset_name="sota_ecm_07_shopify_d2c_subscription_cohort",
        industry=IndustryType.ECOMMERCE,
        sub_domain="customer_retention_clv_and_rfm",
        rows=[
            {"subscriber_id": "SUB1", "subscription_plan": "monthly_pro", "first_order_date": "2024-06-01", "mrr_usd": 49.0, "cac_usd": 65.0, "ltv_realized": 441.0, "discount_code": "WELCOME10", "churned_subscriber": 0},
            {"subscriber_id": "SUB1", "subscription_plan": "monthly_pro", "first_order_date": "2024-06-01", "mrr_usd": 49.0, "cac_usd": 65.0, "ltv_realized": 490.0, "discount_code": "WELCOME10", "churned_subscriber": 0},
            {"subscriber_id": "SUB2", "subscription_plan": "monthly_basic", "first_order_date": "2024-09-01", "mrr_usd": 29.0, "cac_usd": 55.0, "ltv_realized": 58.0, "discount_code": "FLASH50", "churned_subscriber": 1},
            {"subscriber_id": "SUB3", "subscription_plan": "annual_vip", "first_order_date": "2024-03-01", "mrr_usd": 79.0, "cac_usd": 90.0, "ltv_realized": 948.0, "discount_code": "NONE", "churned_subscriber": 0},
        ],
    ),
    # 23) Amazon Marketplace Seller Buy-Box
    _make_entry(
        dataset_name="sota_ecm_08_amazon_marketplace_seller_buy_box",
        industry=IndustryType.ECOMMERCE,
        sub_domain="merchandising_basket_and_conversion_funnel",
        rows=[
            {"asin": "B08N5WRWNW", "seller_id": "SEL-1", "glance_views": 4200, "buy_box_win_pct": 88.5, "unit_session_percentage": 14.2, "ordered_product_sales": 18500.0, "return_rate_pct": 3.2},
            {"asin": "B08N5WRWNW", "seller_id": "SEL-1", "glance_views": 4600, "buy_box_win_pct": 91.0, "unit_session_percentage": 15.1, "ordered_product_sales": 21200.0, "return_rate_pct": 3.0},
            {"asin": "B09G9FPHY6", "seller_id": "SEL-2", "glance_views": 1900, "buy_box_win_pct": 42.0, "unit_session_percentage": 5.4, "ordered_product_sales": 4100.0, "return_rate_pct": 11.8},
            {"asin": "B07ZPKN6YR", "seller_id": "SEL-3", "glance_views": 3100, "buy_box_win_pct": 76.0, "unit_session_percentage": 11.0, "ordered_product_sales": 12400.0, "return_rate_pct": 4.5},
        ],
    ),
    # 24) Sponsored Ads CTR & ROAS Attribution
    _make_entry(
        dataset_name="sota_ecm_09_sponsored_ads_ctr_roas_attribution",
        industry=IndustryType.ECOMMERCE,
        sub_domain="experimentation_ab_testing_and_promotions",
        rows=[
            {"campaign_id": "CMP-1", "ad_group_id": "AG-1", "user_cookie_id": "CK-1", "ad_spend_usd": 250.0, "impressions": 18000, "clicks": 540, "add_to_cart_events": 95, "attributed_gmv_7d": 1350.0, "roas": 5.40},
            {"campaign_id": "CMP-1", "ad_group_id": "AG-2", "user_cookie_id": "CK-1", "ad_spend_usd": 180.0, "impressions": 12000, "clicks": 390, "add_to_cart_events": 72, "attributed_gmv_7d": 990.0, "roas": 5.50},
            {"campaign_id": "CMP-2", "ad_group_id": "AG-3", "user_cookie_id": "CK-2", "ad_spend_usd": 400.0, "impressions": 45000, "clicks": 310, "add_to_cart_events": 18, "attributed_gmv_7d": 320.0, "roas": 0.80},
            {"campaign_id": "CMP-3", "ad_group_id": "AG-4", "user_cookie_id": "CK-3", "ad_spend_usd": 300.0, "impressions": 22000, "clicks": 660, "add_to_cart_events": 130, "attributed_gmv_7d": 1680.0, "roas": 5.60},
        ],
    ),
    # 25) Retail Promo Price Elasticity
    _make_entry(
        dataset_name="sota_ecm_10_retail_promo_price_elasticity",
        industry=IndustryType.ECOMMERCE,
        sub_domain="experimentation_ab_testing_and_promotions",
        rows=[
            {"sku_id": "SKU-101", "category_name": "apparel", "regular_price": 80.0, "promo_price": 60.0, "discount_depth_pct": 25.0, "endcap_display_flag": 1, "units_sold": 340, "gross_margin_usd": 6800.0},
            {"sku_id": "SKU-101", "category_name": "apparel", "regular_price": 80.0, "promo_price": 80.0, "discount_depth_pct": 0.0, "endcap_display_flag": 0, "units_sold": 110, "gross_margin_usd": 4400.0},
            {"sku_id": "SKU-102", "category_name": "footwear", "regular_price": 120.0, "promo_price": 72.0, "discount_depth_pct": 40.0, "endcap_display_flag": 1, "units_sold": 290, "gross_margin_usd": 3480.0},
            {"sku_id": "SKU-103", "category_name": "accessories", "regular_price": 45.0, "promo_price": 36.0, "discount_depth_pct": 20.0, "endcap_display_flag": 0, "units_sold": 195, "gross_margin_usd": 3120.0},
        ],
    ),
    # 26) Cart Abandonment Checkout Funnel
    _make_entry(
        dataset_name="sota_ecm_11_cart_abandonment_checkout_funnel",
        industry=IndustryType.ECOMMERCE,
        sub_domain="merchandising_basket_and_conversion_funnel",
        rows=[
            {"session_id": "SES-1", "customer_id": "C-10", "pdp_views": 12, "add_to_cart_count": 3, "checkout_started": 1, "payment_submitted": 1, "order_completed": 1, "cart_value_usd": 145.0},
            {"session_id": "SES-2", "customer_id": "C-10", "pdp_views": 8, "add_to_cart_count": 2, "checkout_started": 1, "payment_submitted": 0, "order_completed": 0, "cart_value_usd": 98.0},
            {"session_id": "SES-3", "customer_id": "C-11", "pdp_views": 15, "add_to_cart_count": 4, "checkout_started": 1, "payment_submitted": 1, "order_completed": 1, "cart_value_usd": 210.0},
            {"session_id": "SES-4", "customer_id": "C-12", "pdp_views": 6, "add_to_cart_count": 1, "checkout_started": 0, "order_completed": 0, "payment_submitted": 0, "cart_value_usd": 55.0},
        ],
    ),
    # 27) Return Abuse & Wardrobing Fraud
    _make_entry(
        dataset_name="sota_ecm_12_return_abuse_wardrobing_fraud",
        industry=IndustryType.ECOMMERCE,
        sub_domain="merchandising_basket_and_conversion_funnel",
        rows=[
            {"rma_id": "RMA-1", "order_id": "ORD-91", "customer_id": "CUST-W1", "item_category": "evening_dress", "order_gmv": 420.0, "refund_claimed_usd": 420.0, "days_to_return": 29, "historical_return_ratio": 0.88, "wardrobing_fraud_flag": 1},
            {"rma_id": "RMA-2", "order_id": "ORD-92", "customer_id": "CUST-W1", "item_category": "designer_bag", "order_gmv": 680.0, "refund_claimed_usd": 680.0, "days_to_return": 28, "historical_return_ratio": 0.91, "wardrobing_fraud_flag": 1},
            {"rma_id": "RMA-3", "order_id": "ORD-93", "customer_id": "CUST-N1", "item_category": "basic_tee", "order_gmv": 95.0, "refund_claimed_usd": 25.0, "days_to_return": 4, "historical_return_ratio": 0.08, "wardrobing_fraud_flag": 0},
            {"rma_id": "RMA-4", "order_id": "ORD-94", "customer_id": "CUST-N2", "item_category": "running_shoes", "order_gmv": 150.0, "refund_claimed_usd": 0.0, "days_to_return": 0, "historical_return_ratio": 0.04, "wardrobing_fraud_flag": 0},
        ],
    ),
    # 28) Loyalty Tier & Points Redemption CLV
    _make_entry(
        dataset_name="sota_ecm_13_loyalty_tier_points_redemption_clv",
        industry=IndustryType.ECOMMERCE,
        sub_domain="customer_retention_clv_and_rfm",
        rows=[
            {"loyalty_member_id": "LM-1", "tier_level": "Platinum", "recency_days": 4, "purchase_frequency_12m": 18, "monetary_spend_12m": 2450.0, "points_redeemed": 12000, "predicted_clv_12m": 2800.0},
            {"loyalty_member_id": "LM-1", "tier_level": "Platinum", "recency_days": 2, "purchase_frequency_12m": 19, "monetary_spend_12m": 2610.0, "points_redeemed": 15000, "predicted_clv_12m": 2950.0},
            {"loyalty_member_id": "LM-2", "tier_level": "Silver", "recency_days": 45, "purchase_frequency_12m": 3, "monetary_spend_12m": 210.0, "points_redeemed": 500, "predicted_clv_12m": 190.0},
            {"loyalty_member_id": "LM-3", "tier_level": "Gold", "recency_days": 12, "purchase_frequency_12m": 9, "monetary_spend_12m": 980.0, "points_redeemed": 4500, "predicted_clv_12m": 1150.0},
        ],
    ),
    # 29) Multi-Touch CAC & Payback Attribution
    _make_entry(
        dataset_name="sota_ecm_14_multi_touch_cac_payback_attribution",
        industry=IndustryType.ECOMMERCE,
        sub_domain="experimentation_ab_testing_and_promotions",
        rows=[
            {"customer_id": "MC-1", "first_touch_utm": "meta_prospecting", "last_touch_utm": "google_brand", "marketing_touches": 5, "cac_spend_usd": 42.0, "first_order_gmv": 115.0, "repeat_gmv_90d": 180.0, "net_contribution_usd": 135.0},
            {"customer_id": "MC-1", "first_touch_utm": "meta_prospecting", "last_touch_utm": "email_vip", "marketing_touches": 2, "cac_spend_usd": 8.0, "first_order_gmv": 95.0, "repeat_gmv_90d": 210.0, "net_contribution_usd": 160.0},
            {"customer_id": "MC-2", "first_touch_utm": "tiktok_video", "last_touch_utm": "tiktok_retargeting", "marketing_touches": 7, "cac_spend_usd": 68.0, "first_order_gmv": 75.0, "repeat_gmv_90d": 0.0, "net_contribution_usd": -22.0},
            {"customer_id": "MC-3", "first_touch_utm": "organic_seo", "last_touch_utm": "direct", "marketing_touches": 1, "cac_spend_usd": 5.0, "first_order_gmv": 140.0, "repeat_gmv_90d": 260.0, "net_contribution_usd": 230.0},
        ],
    ),
    # 30) Flash Sale Drop Queue Conversion
    _make_entry(
        dataset_name="sota_ecm_15_flash_sale_drop_queue_conversion",
        industry=IndustryType.ECOMMERCE,
        sub_domain="merchandising_basket_and_conversion_funnel",
        rows=[
            {"flash_sale_id": "FS-1", "user_id": "FU-1", "queue_wait_seconds": 18, "cart_size": 2, "sku_unit_price": 180.0, "checkout_latency_ms": 340, "payment_declined_flag": 0, "purchased_gmv": 360.0},
            {"flash_sale_id": "FS-1", "user_id": "FU-1", "queue_wait_seconds": 12, "cart_size": 1, "sku_unit_price": 220.0, "checkout_latency_ms": 290, "payment_declined_flag": 0, "purchased_gmv": 220.0},
            {"flash_sale_id": "FS-1", "user_id": "FU-2", "queue_wait_seconds": 420, "cart_size": 1, "sku_unit_price": 180.0, "checkout_latency_ms": 4800, "payment_declined_flag": 1, "purchased_gmv": 0.0},
            {"flash_sale_id": "FS-2", "user_id": "FU-3", "queue_wait_seconds": 35, "cart_size": 3, "sku_unit_price": 150.0, "checkout_latency_ms": 410, "payment_declined_flag": 0, "purchased_gmv": 450.0},
        ],
    ),
]


@pytest.mark.parametrize("ds", BANKING_SOTA_DATASETS, ids=lambda d: d["dataset_name"])
def test_sota_banking_15_datasets(ds: dict[str, Any]) -> None:
    harness = BankingHarness()
    orchestrator = HarnessOrchestrator()

    profile = profile_tabular_data(ds["dataset_name"], ds["rows"])
    affinity = harness.detect_affinity(profile)
    assert affinity >= 0.70, f"{ds['dataset_name']} banking affinity too low: {affinity}"

    sub_domain = harness.detect_sub_domain(profile)
    assert sub_domain in BANKING_SUB_DOMAINS

    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name=ds["dataset_name"], rows=ds["rows"])
    )
    assert resp.routing_decision.primary_industry == IndustryType.BANKING
    payload = resp.primary_harness
    assert payload.industry == IndustryType.BANKING
    assert len(payload.what_is_critical) >= 3
    assert len(payload.what_to_ignore) >= 2
    assert len(payload.analysis_angles) >= 6
    assert len(payload.quality_gates) >= 6
    assert len(payload.real_data_findings) >= 2


@pytest.mark.parametrize("ds", ECOMMERCE_SOTA_DATASETS, ids=lambda d: d["dataset_name"])
def test_sota_ecommerce_15_datasets(ds: dict[str, Any]) -> None:
    harness = EcommerceHarness()
    orchestrator = HarnessOrchestrator()

    profile = profile_tabular_data(ds["dataset_name"], ds["rows"])
    affinity = harness.detect_affinity(profile)
    assert affinity >= 0.70, f"{ds['dataset_name']} ecommerce affinity too low: {affinity}"

    sub_domain = harness.detect_sub_domain(profile)
    assert sub_domain in ECOMMERCE_SUB_DOMAINS

    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name=ds["dataset_name"], rows=ds["rows"])
    )
    assert resp.routing_decision.primary_industry == IndustryType.ECOMMERCE
    payload = resp.primary_harness
    assert payload.industry == IndustryType.ECOMMERCE
    assert len(payload.what_is_critical) >= 3
    assert len(payload.what_to_ignore) >= 2
    assert len(payload.analysis_angles) >= 6
    assert len(payload.quality_gates) >= 6
    assert len(payload.real_data_findings) >= 2
