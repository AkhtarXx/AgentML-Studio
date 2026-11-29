"""Deep domain knowledge playbooks for Banking & Financial Services data analysis.

Inspired by winning Kaggle solutions (Amex Default Prediction, Home Credit Default Risk,
IEEE-CIS Fraud Detection) and Basel III / retail & commercial banking analytics.
"""

from __future__ import annotations

from typing import Any

from libs.harness_core.models import (
    AnalysisAngle,
    CompetitionInsight,
    CriticalityLevel,
    QualityGate,
)

SUB_DOMAINS: tuple[str, ...] = (
    "credit_risk_and_default",
    "transaction_fraud_and_aml",
    "loan_portfolio_and_deposits",
)

# Keywords and weights for overall banking affinity detection
BANKING_AFFINITY_KEYWORDS: dict[str, float] = {
    "loan": 1.0,
    "credit": 1.0,
    "default": 1.2,
    "dpd": 1.3,
    "days_past_due": 1.4,
    "fico": 1.4,
    "bureau": 1.3,
    "utilization": 1.1,
    "interest_rate": 1.1,
    "principal": 1.1,
    "installment": 1.2,
    "fraud": 1.2,
    "isfraud": 1.5,
    "is_fraud": 1.5,
    "chargeback": 1.3,
    "card": 0.9,
    "card1": 1.4,
    "card2": 1.2,
    "addr1": 1.1,
    "productcd": 1.3,
    "transactiondt": 1.4,
    "transactionamt": 1.4,
    "aml": 1.4,
    "kyc": 1.2,
    "collateral": 1.1,
    "lgd": 1.5,
    "ead": 1.5,
    "pd": 1.1,
    "delinquen": 1.3,
    "npl": 1.3,
    "mortgage": 1.1,
    "overdraft": 1.1,
    "borrower": 1.1,
    "dti": 1.2,
    "debt_to_income": 1.3,
    "charge_off": 1.3,
    "merchant": 0.8,
    "sk_id_curr": 1.5,
    "amt_credit": 1.5,
    "amt_annuity": 1.5,
    "amt_income_total": 1.4,
    "amt_goods_price": 1.3,
    "ext_source": 1.5,
    "ext_source_1": 1.5,
    "ext_source_2": 1.5,
    "ext_source_3": 1.5,
    "days_birth": 1.2,
    "days_employed": 1.2,
    "days_instalment": 1.4,
    "days_entry_payment": 1.4,
    "p_2": 1.4,
    "d_39": 1.4,
    "b_1": 1.3,
    "s_3": 1.3,
    "loan_amnt": 1.4,
    "int_rate": 1.3,
    "fico_range_low": 1.5,
    "recoveries": 1.3,
    "loan_status": 1.3,
    "checking_status": 1.3,
    "credit_history": 1.4,
    "credit_amount": 1.3,
    "savings_status": 1.2,
    "installment_rate": 1.3,
    "credit_risk": 1.4,
    "revolvingutilizationofunsecuredlines": 1.6,
    "numberoftime30_59dayspastduenotworse": 1.6,
    "numberoftimes90dayslate": 1.6,
    "seriousdlqin2yrs": 1.6,
    "debtratio": 1.4,
    "limit_bal": 1.5,
    "pay_0": 1.3,
    "pay_2": 1.3,
    "bill_amt1": 1.3,
    "bill_amt2": 1.3,
    "pay_amt1": 1.3,
    "default_payment_next_month": 1.6,
    "v14": 1.3,
    "v17": 1.3,
    "wire_id": 1.4,
    "remitter_bic": 1.5,
    "beneficiary_bic": 1.5,
    "jurisdiction_risk_score": 1.4,
    "wire_amount_usd": 1.4,
    "pep_flag": 1.5,
    "sar_filed": 1.5,
    "structuring_alert": 1.5,
    "obligor_id": 1.4,
    "internal_rating": 1.3,
    "pd_1yr": 1.5,
    "lgd_downturn": 1.5,
    "ead_drawn": 1.5,
    "undrawn_commitment": 1.4,
    "rwa": 1.5,
    "ifrs9_stage": 1.5,
    "loan_seq_num": 1.4,
    "orig_upb": 1.4,
    "curr_upb": 1.4,
    "orig_interest_rate": 1.4,
    "cltv": 1.4,
    "fico_orig": 1.5,
    "prepayment_penalty_flag": 1.4,
    "zero_bal_code": 1.3,
    "casa_balance": 1.5,
    "term_deposit_balance": 1.5,
    "net_interest_margin_bps": 1.5,
    "rate_sensitivity_beta": 1.3,
    "outflow_30d_pct": 1.2,
    "deposit_churn_flag": 1.4,
    "loan_id": 1.3,
    "vehicle_book_value": 1.2,
    "ltv_pct": 1.4,
    "repo_date": 1.3,
    "auction_proceeds": 1.3,
    "charged_off": 1.4,
    "nameorig": 1.4,
    "oldbalanceorg": 1.5,
    "newbalanceorig": 1.5,
    "namedest": 1.4,
    "oldbalancedest": 1.5,
    "newbalancedest": 1.5,
    "sme_customer_id": 1.3,
    "overdraft_limit": 1.5,
    "drawn_balance": 1.4,
    "ebitda_interest_coverage": 1.3,
    "days_overdrawn": 1.4,
    "collateral_haircut_pct": 1.4,
    "npl_default_flag": 1.5,
}

# Sub-domain keyword signatures
SUB_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "credit_risk_and_default": (
        "default",
        "dpd",
        "days_past_due",
        "fico",
        "fico_range_low",
        "bureau",
        "credit_score",
        "utilization",
        "dti",
        "debt_to_income",
        "debtratio",
        "pd",
        "pd_1yr",
        "lgd",
        "lgd_downturn",
        "ead",
        "ead_drawn",
        "rwa",
        "ifrs9_stage",
        "obligor_id",
        "delinquen",
        "installment",
        "installment_rate",
        "charge_off",
        "charged_off",
        "loan_amnt",
        "loan_status",
        "checking_status",
        "credit_history",
        "credit_amount",
        "credit_risk",
        "revolvingutilizationofunsecuredlines",
        "numberoftime30_59dayspastduenotworse",
        "numberoftimes90dayslate",
        "seriousdlqin2yrs",
        "limit_bal",
        "pay_0",
        "bill_amt1",
        "default_payment_next_month",
        "overdraft_limit",
        "days_overdrawn",
        "npl_default_flag",
        "bankruptcy",
        "ext_source",
        "ext_source_1",
        "ext_source_2",
        "ext_source_3",
        "sk_id_curr",
        "amt_credit",
        "amt_annuity",
        "amt_income_total",
        "days_birth",
        "days_employed",
        "p_2",
        "d_39",
        "b_1",
        "s_3",
        "delq",
        "riskperformance",
        "risk_performance",
    ),
    "transaction_fraud_and_aml": (
        "fraud",
        "is_fraud",
        "isfraud",
        "chargeback",
        "aml",
        "kyc",
        "merchant",
        "mcc",
        "card",
        "card1",
        "card2",
        "addr1",
        "dist1",
        "productcd",
        "transactiondt",
        "transactionamt",
        "v1",
        "v2",
        "v3",
        "v4",
        "v14",
        "v17",
        "wire_id",
        "remitter_bic",
        "beneficiary_bic",
        "jurisdiction_risk_score",
        "wire_amount_usd",
        "pep_flag",
        "sar_filed",
        "structuring_alert",
        "nameorig",
        "oldbalanceorg",
        "newbalanceorig",
        "namedest",
        "oldbalancedest",
        "newbalancedest",
        "device",
        "devicetype",
        "deviceinfo",
        "ip_address",
        "velocity",
        "transaction",
        "txn",
        "structuring",
        "sar",
        "pos",
    ),
    "loan_portfolio_and_deposits": (
        "nim",
        "net_interest",
        "net_interest_margin_bps",
        "deposit",
        "casa",
        "casa_balance",
        "term_deposit_balance",
        "rate_sensitivity_beta",
        "outflow_30d_pct",
        "deposit_churn_flag",
        "prepayment",
        "prepayment_penalty_flag",
        "orig_upb",
        "curr_upb",
        "orig_interest_rate",
        "loan_seq_num",
        "zero_bal_code",
        "cpr",
        "smm",
        "npl",
        "vintage",
        "maturity",
        "tenure",
        "term",
        "collateral",
        "collateral_haircut_pct",
        "vehicle_book_value",
        "ltv",
        "ltv_pct",
        "cltv",
        "loan_to_value",
        "yield",
        "spread",
        "origination",
        "roll_rate",
    ),
}

# Critical field pattern templates matched dynamically against DatasetProfile columns
CRITICAL_FIELD_PATTERNS: list[dict[str, Any]] = [
    {
        "field_pattern": r"(dpd|days_past_due|delinquen|past_due|arrears|overdue|mob|months_on_book|d_39|days_entry_payment|days_instalment)",
        "keywords": (
            "dpd",
            "days_past_due",
            "delinquen",
            "past_due",
            "arrears",
            "overdue",
            "mob",
            "months_on_book",
            "d_39",
            "days_entry_payment",
            "days_instalment",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Delinquency and Days Past Due (DPD) trajectories are the strongest predictors of Probability of Default "
            "(PD), Basel III 90+ DPD default triggers, and roll-rate transition matrices."
        ),
        "handling_instruction": (
            "Bucket into regulatory delinquency states (Current, 1-29, 30-59, 60-89, 90+ DPD), compute historical max "
            "DPD, velocity of delinquency deterioration (last statement vs 3/6-month rolling mean), and time since last "
            "30+ DPD event."
        ),
        "pitfalls": [
            "Treating right-censored immature loans (low Months-on-Book) as permanent non-defaults without vintage adjustment.",
            "Ignoring structural NaNs where no prior delinquency exists (impute with -1 or explicit 'never delinquent' indicator).",
        ],
    },
    {
        "field_pattern": r"(utilization|balance|limit|credit_limit|drawn|undrawn|ltv|loan_to_value|dti|debt_to_income|principal|installment|amt_credit|amt_annuity|amt_income_total|b_1|s_3)",
        "keywords": (
            "utilization",
            "balance",
            "limit",
            "credit_limit",
            "drawn",
            "undrawn",
            "ltv",
            "loan_to_value",
            "dti",
            "debt_to_income",
            "principal",
            "installment",
            "amt_credit",
            "amt_annuity",
            "amt_income_total",
            "b_1",
            "s_3",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Exposure at Default (EAD), credit utilization (balance / limit), and payment burden ratios (installment / income) "
            "capture borrower liquidity exhaustion and credit line run-up prior to default."
        ),
        "handling_instruction": (
            "Engineer domain ratios: utilization = balance / NullIf(credit_limit, 0), payment-to-balance = payment / balance, "
            "installment-to-income (AMT_ANNUITY / AMT_INCOME_TOTAL), and Amex-style last-statement minus mean-statement utilization deltas."
        ),
        "pitfalls": [
            "Dividing by zero credit limit or zero income without epsilon/clipping guards.",
            "Allowing negative principal or credit limit corruption to invert ratio directions.",
        ],
    },
    {
        "field_pattern": r"(amount|txn_amt|transaction_amt|transactionamt|payment_amt|disbursed|timestamp|txn_date|transaction_dt|transactiondt|origination_date|statement_date|s_2)",
        "keywords": (
            "amount",
            "txn_amt",
            "transaction_amt",
            "transactionamt",
            "payment_amt",
            "disbursed",
            "timestamp",
            "txn_date",
            "transaction_dt",
            "transactiondt",
            "origination_date",
            "statement_date",
            "date",
            "s_2",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Transaction timestamps and monetary amounts anchor velocity windows, payment lag calculations "
            "(actual payment date minus due date), AML structuring threshold proximity, and out-of-time validation splits."
        ),
        "handling_instruction": (
            "Sort chronologically per entity; compute time-since-last-transaction delta, rolling 1h/24h/7d count and "
            "amount z-scores per card/customer, cents/fractional patterns (IEEE-CIS decimal analysis), and enforce strict "
            "Out-of-Time (OOT) train/validation splitting."
        ),
        "pitfalls": [
            "Using standard random K-Fold across temporal transactions, causing future transaction velocity to leak into past predictions.",
            "Ignoring log1p transformation or quantile binning on heavily right-skewed monetary amounts.",
        ],
    },
    {
        "field_pattern": r"(fico|credit_score|bureau|credit_history|ext_source|ext_source_1|ext_source_2|ext_source_3|p_2|risk_grade|rating|inquiry|inquiries)",
        "keywords": (
            "fico",
            "credit_score",
            "bureau",
            "credit_history",
            "ext_source",
            "ext_source_1",
            "ext_source_2",
            "ext_source_3",
            "p_2",
            "risk_grade",
            "rating",
            "inquiry",
            "inquiries",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "External credit bureau scores and internal risk scores (e.g. Amex P_2, Home Credit EXT_SOURCE_1/2/3) provide "
            "orthogonal default visibility."
        ),
        "handling_instruction": (
            "Preserve missingness indicator flags (missing bureau score is informative for thin-file borrowers), "
            "compute pairwise products/differences/means across external bureau sources, and apply monotonic Weight of "
            "Evidence (WoE) binning for scorecard interpretability."
        ),
        "pitfalls": [
            "Mean-imputing missing bureau scores without an `is_thin_file_missing` indicator column.",
            "Overfitting high-granularity raw score fluctuations without monotonicity constraints.",
        ],
    },
    {
        "field_pattern": r"(default|is_default|target|is_fraud|isfraud|fraud|chargeback|npl_flag|bad_flag|class|loan_status|credit_risk|seriousdlqin2yrs|sar_filed|structuring_alert|application_denied|label)",
        "keywords": (
            "default",
            "is_default",
            "target",
            "is_fraud",
            "isfraud",
            "fraud",
            "chargeback",
            "npl_flag",
            "bad_flag",
            "class",
            "loan_status",
            "credit_risk",
            "seriousdlqin2yrs",
            "default_payment_next_month",
            "sar_filed",
            "structuring_alert",
            "application_denied",
            "loan_denied",
            "is_denied",
            "label",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Primary supervised learning target defining adverse credit default (typically 90+ DPD / charge-off within "
            "12-month performance window) or confirmed fraudulent transaction."
        ),
        "handling_instruction": (
            "Audit base event rate and class imbalance across vintage cohorts; optimize PR-AUC, Kolmogorov-Smirnov (KS) "
            "statistic, Gini coefficient (2*AUC - 1), or Amex top-4% default capture rate rather than raw accuracy."
        ),
        "pitfalls": [
            "Using accuracy or unweighted threshold=0.5 on 0.1%-3% fraud/default event rates.",
            "Computing target encoding or WoE tables on the full dataset before CV splitting.",
        ],
    },
    {
        "field_pattern": r"(customer_id|client_id|borrower_id|sk_id_curr|user_id|account_id|card_id|card1|card2|entity_id|member_id)",
        "keywords": (
            "customer_id",
            "client_id",
            "borrower_id",
            "sk_id_curr",
            "user_id",
            "account_id",
            "card_id",
            "card1",
            "card2",
            "entity_id",
            "member_id",
        ),
        "criticality": CriticalityLevel.RECOMMENDED,
        "reason": (
            "Customer, borrower, or payment instrument entity key required for longitudinal statement/transaction "
            "aggregation (last/mean/std/min/max) and leak-free GroupKFold partitioning."
        ),
        "handling_instruction": (
            "Use EXCLUSIVELY as a grouping key (`groupby(customer_id)`) for panel feature engineering and `GroupKFold` / "
            "`StratifiedGroupKFold` cross-validation so all statements/loans of a customer stay in the same fold. "
            "NEVER pass raw entity IDs as numeric features into tree or linear models."
        ),
        "pitfalls": [
            "Feeding raw `customer_id`, `SK_ID_CURR`, or `account_id` integers directly to GBDTs, causing memorization of training entities.",
            "Splitting multiple statements of the same customer across train and validation sets.",
        ],
    },
    {
        "field_pattern": r"(interest_rate|apr|coupon|spread|nim|collateral|merchant|productcd|device|addr1|dist1|c1|d1|days_birth|days_employed|channel)",
        "keywords": (
            "interest_rate",
            "apr",
            "coupon",
            "spread",
            "nim",
            "collateral",
            "merchant",
            "productcd",
            "device",
            "addr1",
            "dist1",
            "c1",
            "d1",
            "days_birth",
            "days_employed",
            "channel",
        ),
        "criticality": CriticalityLevel.RECOMMENDED,
        "reason": (
            "Pricing/yield drivers (interest rate, spread, collateral) govern risk-adjusted return and Loss Given Default "
            "(LGD), while merchant/device/address/D1 attributes enable IEEE-CIS entity fingerprinting."
        ),
        "handling_instruction": (
            "Validate interest rates are in realistic bounds (0-100% APR or 0.0-1.0 decimal); use out-of-fold target "
            "encoding or frequency encoding for high-cardinality merchant/device/address categoricals."
        ),
        "pitfalls": [
            "Mixing percentage scale (e.g., 12.5) and decimal scale (0.125) interest rates across loan products.",
            "In-fold target encoding of high-cardinality merchant or device IDs without smoothing.",
        ],
    },
]

# Fields that MUST be ignored, dropped, or quarantined due to leakage, PII, or noise
IGNORE_FIELD_PATTERNS: list[dict[str, Any]] = [
    {
        "field_pattern": r"(charge_off_date|charge_off_amt|chargeoff|recovery|recovery_amount|collection_fee|collection_status|write_off|foreclosure|settlement_amt|legal_action|post_default|chargeback_date|next_payment_status|next_statement_status|fraud_confirmed_after_review|post_outcome|post_disbursal)",
        "keywords": (
            "charge_off_date",
            "charge_off_amt",
            "chargeoff",
            "recovery",
            "recovery_amount",
            "collection_fee",
            "collection_status",
            "write_off",
            "foreclosure",
            "settlement_amt",
            "legal_action",
            "post_default",
            "chargeback_date",
            "next_payment_status",
            "next_statement_status",
            "next_period_status",
            "fraud_confirmed_after_review",
            "fraud_confirmed",
            "after_review",
            "post_outcome",
            "post_decision",
            "post_disbursal",
            "post_approval",
            "post_chargeback",
        ),
        "criticality": CriticalityLevel.IGNORE_OR_DROP,
        "reason": (
            "SEVERE TARGET LEAKAGE: Post-default recovery, collection fees, charge-off dates, write-off fields, and "
            "next-window/post-outcome columns (next_payment_status, fraud_confirmed_after_review) are only populated "
            "AFTER a default or fraud event has already occurred."
        ),
        "handling_instruction": (
            "DROP IMMEDIATELY from all PD/Fraud predictive feature matrices. Isolate strictly for post-default Loss Given "
            "Default (LGD) workout modeling on the defaulted sub-population only."
        ),
        "pitfalls": [
            "Including `recovery_amount` or `collection_fee` in PD models yields fake 0.999+ AUC in offline CV and complete production failure.",
            "Keeping `next_payment_status` or `fraud_confirmed_after_review` as features trains on the very outcome you must predict.",
        ],
    },
    {
        "field_pattern": r"(uuid|guid|tx_hash|transaction_id|row_id|record_id|id_code|ssn|tax_id|national_id|iban|swift|routing_number)",
        "keywords": (
            "uuid",
            "guid",
            "tx_hash",
            "transaction_id",
            "row_id",
            "record_id",
            "id_code",
            "ssn",
            "tax_id",
            "national_id",
            "iban",
            "swift",
            "routing_number",
        ),
        "criticality": CriticalityLevel.IGNORE_OR_DROP,
        "reason": (
            "High-cardinality unique row surrogates (UUIDs, transaction hashes) and sensitive government/bank identifiers "
            "(SSN, IBAN) carry zero generalizable signal and introduce severe overfitting and regulatory PII risk."
        ),
        "handling_instruction": (
            "Drop row-level UUIDs/hashes before modeling; mask or drop SSN/tax_id/IBAN after any upstream deduplication."
        ),
        "pitfalls": [
            "Label-encoding unique transaction IDs, which leaks chronological ordering or database shard creation artifacts.",
        ],
    },
    {
        "field_pattern": r"(full_name|first_name|last_name|email|phone|mobile|street_address|raw_narrative| internal_memo|etl_batch|ingest_ts|sys_created)",
        "keywords": (
            "full_name",
            "first_name",
            "last_name",
            "email",
            "phone",
            "mobile",
            "street_address",
            "raw_narrative",
            "internal_memo",
            "etl_batch",
            "ingest_ts",
            "sys_created",
        ),
        "criticality": CriticalityLevel.IGNORE_OR_DROP,
        "reason": (
            "Unmasked customer PII and internal ETL ingestion metadata violate fair-lending / GDPR governance and add "
            "non-stationary batch artifacts."
        ),
        "handling_instruction": (
            "Strip raw PII names/contacts (extract domain-level email provider or area-code match flags if permitted in "
            "fraud use cases, then drop raw strings) and drop all ETL pipeline audit columns."
        ),
        "pitfalls": [
            "Retaining ETL batch IDs when positive/negative classes were backfilled in separate database loads.",
        ],
    },
]

# Deep domain playbooks keyed by sub-domain
BANKING_PLAYBOOKS: dict[str, dict[str, Any]] = {
    "credit_risk_and_default": {
        "title": "Retail & Commercial Credit Risk, Scorecard & Default Prediction (Basel III / IFRS 9)",
        "description": (
            "End-to-end playbook for Probability of Default (PD), Loss Given Default (LGD), and Exposure at Default (EAD) "
            "modeling, synthesis of Weight of Evidence (WoE) & Information Value (IV) scorecards, and longitudinal "
            "statement/bureau aggregation inspired by Amex Default Prediction and Home Credit Default Risk."
        ),
        "core_kpis": [
            "Probability of Default (PD) & Expected Credit Loss (ECL = PD * LGD * EAD)",
            "Gini Coefficient (2 * ROC_AUC - 1) & Kolmogorov-Smirnov (KS) Maximum Separation",
            "Amex Metric (Normalized Gini + Top 4% Default Capture Rate)",
            "Information Value (IV) & Population Stability Index (PSI)",
            "Vintage Cumulative Default Rate by Months-on-Book (MOB)",
            "Brier Score & Decile Reliability (PD calibration) + Adverse-Impact Ratio (AIR; the four-fifths screen is an EEOC employment-law convention - always report counts + significance, never a ratio-only pass/fail)",
        ],
        "regulatory_invariants": [
            "Monotonic relationship between key risk drivers (FICO, DPD, utilization) and predicted PD where required by SR 26-2 model risk governance (supersedes SR 11-7, April 2026).",
            "Strict rejection of post-default collection/recovery fields in PD feature sets.",
            "Out-of-Time (OOT) validation and PSI monitoring (< 0.10 stable, 0.10-0.25 moderate drift, > 0.25 major shift - conventional bands per Lewis 1994 / Siddiqi 'rules of thumb, not definitive', reported with n, bin count, and a chi-square-scaled p-value).",
            "ECOA/Reg B fair lending: prohibited bases (race, sex, marital status, religion, national origin) never enter credit models; age and zip/geography proxies need documented business necessity; adverse-action notices must give specific, accurate principal reasons even for AI/complex models (12 CFR 1002.9(b)(2) - circulars 2022-03 & 2023-03 withdrawn 2025-05-12; the regulation's specific-reasons duty remains); screen outcomes with AIR and SMD every monitoring cycle, reported with group counts and significance - AIR is an EEOC employment-law screening convention (UGESP), not a lending legal threshold, and the Reg B effects test was removed (rule effective 2026-07-21), so record the jurisdiction (US-ECOA / US-FHA / state / EU) alongside every disparity screen.",
        ],
        "workflow": [
            "Target & Vintage Definition Audit: Confirm default horizon (e.g., 90+ DPD within 12 months), check right-censoring on recent originations, and audit class balance.",
            "Leakage & Post-Event Quarantine: Scan and drop post-default columns (`charge_off_date`, `recovery_amount`, `collection_fee`, `write_off`).",
            "Longitudinal Customer Statement & Bureau Aggregation: Group by `customer_id` to compute `last`, `first`, `mean`, `std`, `min`, `max`, `last - mean` delta, and `last / mean` ratio features across statement cycles and bureau installment histories.",
            "Domain Ratio Engineering: Compute credit utilization (`balance / credit_limit`), debt-to-income (`DTI`), payment-to-minimum-due ratio, installment payment lag (`days_entry_payment - days_instalment`), and external bureau composite scores.",
            "Weight of Evidence (WoE) & Information Value (IV) Screening: Apply 5-10-bin quantile monotonic optimal binning (treating missing values as a separate bin), rank features by IV (Siddiqi bands 0.02-0.1 weak, 0.1-0.3 medium, 0.3+ strong; the '>0.5 suspicious' cutoff is a community convention not in Siddiqi's bands - investigate for leakage, never auto-reject), check WoE sign consistency, and carry the inferred directions into GBDT `monotone_constraints`.",
            "Fair-Lending & Adverse-Action Testing: Exclude ECOA prohibited-basis columns, document business necessity for age/zip proxies, compute the four-fifths AIR and SMD by protected group WITH counts and significance (Fisher exact) - never a ratio-only pass/fail (the four-fifths rule is an EEOC employment-law screening convention (UGESP); the Reg B effects test was removed, rule effective 2026-07-21) - and verify the model can emit specific principal-reason codes for every adverse action.",
            "Leak-Free Validation & Calibration: Validate with `StratifiedGroupKFold(groups=customer_id)` plus an Out-of-Time (OOT) holdout window; evaluate KS, Gini, Decile Lift, Brier/reliability calibration, and PSI across time.",
        ],
    },
    "transaction_fraud_and_aml": {
        "title": "Payment Transaction Fraud Detection & AML / Structuring Typology Analytics",
        "description": (
            "High-velocity payment fraud and Anti-Money Laundering (AML) analytics inspired by IEEE-CIS Fraud Detection "
            "top solutions, emphasizing latent entity/UID reconstruction, multi-horizon velocity windows, and PR-AUC "
            "optimization under extreme class imbalance."
        ),
        "core_kpis": [
            "Precision-Recall AUC (PR-AUC / Average Precision) & ROC-AUC",
            "Recall / Fraud Capture Rate at Fixed False Positive Rate (FPR <= 1% or Alert Budget Top-K%)",
            "Dollar-Weighted Fraud Capture Rate (Value Detection Rate)",
            "False Positive to True Positive Ratio (Alert Investigation Efficiency)",
        ],
        "regulatory_invariants": [
            "Strict temporal ordering: velocity, uid aggregations, and target encodings must not leak future fraud labels or future transaction bursts.",
            "AML threshold structuring detection around regulatory reporting cutoffs (e.g., $10,000 CTR threshold clusters in [$8,000, $9,999]).",
            "Structuring is multi-dimensional by law (FinCEN): transactions in any amount, across one or more days and institutions, aggregated per originator over rolling windows - never judge single rows alone.",
            "Alert-budget evaluation: a commonly cited (unsourced, provenance unclear) figure is that 90-98% of transaction-monitoring alerts do not lead to a SAR; only 2-4% are commonly cited as actionable — treat as folklore and report precision at review capacity (alerts/analyst/day) on your own data; models are judged on top-K% capture and value detection rate under fixed investigation budgets, backtested out-of-time.",
        ],
        "workflow": [
            "Chronological Integrity & Imbalance Profiling: Verify transaction timestamps are monotonic, quantify fraud rate (often < 1%), and configure PR-AUC + Recall@TopK evaluation.",
            "Latent Client / UID Reconstruction (IEEE-CIS Pattern): Construct composite entity fingerprints (`card1 + addr1 + floor(tx_day - D1)` or `device_hash + email_domain`) to link anonymous cards belonging to the same actor.",
            "Multi-Horizon Velocity & Burst Engineering: Compute time-since-last-transaction and rolling 1h/6h/24h/7d transaction counts, sum of amounts, and unique merchants per UID/card.",
            "Group-Relative Z-Score & Cents Pattern Extraction: Normalize `TransactionAmt` by the UID's and Merchant's historical mean/std (`(amt - uid_mean) / uid_std`), extract decimal/cents component (`amt - floor(amt)`), and flag round-dollar and just-below-threshold structuring amounts.",
            "High-Cardinality Frequency & Out-of-Time Target Encoding: Apply frequency encoding and smoothed time-causal target encoding on merchant category codes (MCC), device info, and billing/shipping address mismatches.",
            "Temporal Block Cross-Validation: Evaluate using expanding or sliding time-block splits (GroupKFold by calendar month / UID) and audit feature drift via PSI.",
        ],
    },
    "loan_portfolio_and_deposits": {
        "title": "Loan Portfolio Performance, Roll-Rate Migration, Prepayment & NIM Analytics",
        "description": (
            "Balance-sheet and portfolio risk analytics covering delinquency roll-rate Markov transition matrices, "
            "Non-Performing Loan (NPL) ratios, Net Interest Margin (NIM) compression, and conditional prepayment / deposit runoff."
        ),
        "core_kpis": [
            "Non-Performing Loan (NPL) Ratio (90+ DPD Balance / Total Gross Loan Balance)",
            "Net Roll-Rate Migration % (Current -> 30 DPD -> 60 DPD -> 90+ DPD -> Charge-Off)",
            "Net Interest Margin (NIM) & Risk-Adjusted Return on Capital (RAROC)",
            "Conditional Prepayment Rate (CPR) / Single Monthly Mortality (SMM)",
            "Coverage Ratio (Loan Loss Allowance / NPL Balance)",
        ],
        "regulatory_invariants": [
            "Principal, credit limit, and EAD balances must be non-negative; interest rates must be normalized to consistent annual decimal/percentage units.",
            "Cohort balance conservation across roll-rate migration states (Opening Balance + Originations - Repayments - Prepayments - Write-offs == Closing Balance).",
        ],
        "workflow": [
            "Balance Sheet & Rate Sanity Gate: Audit for negative principal/limits, mismatched rate scales (bps vs % vs decimal), and missing origination/maturity dates.",
            "Vintage Cohort Construction: Group loans by origination quarter/month and plot cumulative default, prepayment, and utilization curves by Months-on-Book (MOB).",
            "Delinquency Roll-Rate Transition Matrix: Estimate month-over-month transition probabilities across DPD buckets (0, 1-29, 30-59, 60-89, 90-179, 180+ / Write-off) weighted by outstanding principal.",
            "Prepayment & Refinancing Incentive Modeling: Engineer market rate spread (`loan_coupon - current_market_rate`), remaining tenure ratio, and LTV to model early payoff / churn.",
            "Net Interest Margin (NIM) & Stress Testing: Simulate portfolio Expected Credit Loss (ECL = PD * LGD * EAD) and net interest income under baseline and adverse macro rate shocks.",
            "Segment Concentration & Stability Audit: Check HHI concentration across geography/collateral types and PSI drift across origination cohorts.",
        ],
    },
}

# 6+ High-impact banking analysis angles
BANKING_ANALYSIS_ANGLES: list[AnalysisAngle] = [
    AnalysisAngle(
        angle_id="BNK-ANG-01",
        title="Portfolio Delinquency & Roll-Rate Cohort Analysis",
        business_question=(
            "How are loans migrating across delinquency buckets (Current -> 30 -> 60 -> 90+ DPD) and how does cumulative "
            "default risk evolve by origination vintage and Months-on-Book (MOB)?"
        ),
        methodology=(
            "Construct a Markov roll-rate transition matrix weighted by both account count and EAD principal balance; "
            "align accounts by origination vintage and MOB to separate credit underwriting quality from portfolio maturation effects."
        ),
        statistical_or_domain_checks=[
            "Verify 90+ DPD align with regulatory Non-Performing Loan (NPL) / default flags.",
            "Check right-censoring bias in recent origination cohorts (< 6-12 MOB).",
            "Compute cure rates from 30/60 DPD back to Current versus roll-forward rates to 90+ DPD.",
        ],
        key_metrics=[
            "30+/60+/90+ DPD Delinquency Rate (% Count & % Balance)",
            "Net Roll-Rate Transition Probability Matrix",
            "Vintage Cumulative Default Rate @ MOB 6, 12, 24",
            "Non-Performing Loan (NPL) Ratio",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="BNK-ANG-02",
        title="Feature Predictive Power via WoE/IV & Monotonic Binning",
        business_question=(
            "Which credit, bureau, and behavioral ratios possess strong, monotonic predictive power for default/fraud "
            "without violating regulatory interpretability or concealing target leakage?"
        ),
        methodology=(
            "Perform quantile/decision-tree optimal binning with monotonicity constraints on continuous risk drivers, "
            "assigning missing values (`NaN`) to an explicit bin; compute Weight of Evidence "
            "`WoE_i = ln((%Good_i) / (%Bad_i))` and Information Value `IV = sum((%Good_i - %Bad_i) * WoE_i)`."
        ),
        statistical_or_domain_checks=[
            "Classify predictors by IV: <0.02 uninformative, 0.02-0.10 weak, 0.10-0.30 medium, 0.30-0.50 strong.",
            "Flag any feature with IV > 0.50 or single-bin 100% bad rate for target-leakage investigation - IV > 0.5 is a community convention, not in Siddiqi's bands: investigate for leakage, never auto-reject.",
            "Verify economic directionality (e.g., higher FICO must yield lower bad rate; higher utilization must yield higher bad rate).",
        ],
        key_metrics=[
            "Information Value (IV) Ranking",
            "Weight of Evidence (WoE) Monotonicity Compliance",
            "Univariate Gini & KS per Feature",
            "Missing-Bin Event Rate Lift",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="BNK-ANG-03",
        title="Population Stability Index (PSI) & Out-of-Time Drift",
        business_question=(
            "Are input feature distributions and risk score distributions stable across chronological periods "
            "(train vs out-of-time validation / recent origination cohorts)?"
        ),
        methodology=(
            "Partition data chronologically into reference (baseline/train) and recent (OOT) windows; bin continuous "
            "features into 10 reference deciles and compute `PSI = sum((Actual% - Expected%) * ln(Actual% / Expected%))`."
        ),
        statistical_or_domain_checks=[
            "Use the conventional PSI bands as triage only - PSI < 0.10 (no substantial change), 0.10 <= PSI < 0.25 (moderate shift, investigate), PSI >= 0.25 (major shift, recalibrate/drop). The 0.10/0.25 cutoffs are convention (Lewis 1994; Siddiqi: 'rules of thumb, not definitive') with no Type-I/II-error derivation; under SR 26-2-era ongoing monitoring, report n, bin count, and a chi-square-scaled p-value alongside the PSI (du Pisanie et al. 2023), never PSI alone.",
            "Inspect bad-rate calibration drift per score decile across time windows.",
        ],
        key_metrics=[
            "Population Stability Index (PSI) per Feature & Model Score",
            "Characteristic Stability Index (CSI)",
            "Out-of-Time ROC-AUC / PR-AUC Degradation Delta",
        ],
        priority=2,
    ),
    AnalysisAngle(
        angle_id="BNK-ANG-04",
        title="Velocity & Entity-Graph Aggregation for Fraud/Default",
        business_question=(
            "Do longitudinal statement trajectories (last vs historical mean), payment lags, or rapid transaction velocity "
            "bursts across shared cards/devices/addresses signal imminent default or fraud?"
        ),
        methodology=(
            "Aggregate panel records by customer or reconstructed UID (`card1 + addr1 + D1 offset`): compute statement "
            "aggregates (`last`, `mean`, `std`, `min`, `max`, `last - mean`, `last / mean`), installment payment delays "
            "(`payment_date - due_date`), and rolling 1h/24h/7d transaction velocity and amount z-scores."
        ),
        statistical_or_domain_checks=[
            "Ensure all rolling velocity features are strictly time-causal (computed only over `t_prior <= t_current`).",
            "Test AML structuring concentration in the [80%, 99.9%] band below statutory reporting thresholds (e.g., $8,000-$9,999).",
            "Check entity sharing density (number of distinct cards per device/IP/address).",
        ],
        key_metrics=[
            "Last-to-Mean Utilization & Balance Velocity Ratio",
            "1h / 24h / 7d Transaction Count & Amount Z-Score",
            "Installment Days-Past-Due Lag Delta",
            "Shared Device/Address Entity Degree",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="BNK-ANG-05",
        title="Leakage & Post-Event Column Audit",
        business_question=(
            "Does the dataset contain post-default collection, recovery, charge-off, or administrative status columns "
            "that leak future target outcomes into training?"
        ),
        methodology=(
            "Cross-check column names against post-event banking lexicon (`recovery`, `charge_off`, `collection_fee`, "
            "`write_off`, `foreclosure`), inspect conditional null rates (`P(null | target=0)` vs `P(null | target=1)`), "
            "and verify feature availability timestamp relative to prediction observation point."
        ),
        statistical_or_domain_checks=[
            "Check if non-zero or non-null values occur almost exclusively when `target == 1`.",
            "Verify that `customer_id` / entity keys are excluded from raw model inputs and used to enforce `GroupKFold`.",
        ],
        key_metrics=[
            "Leaked Column Count & Names",
            "Conditional Non-Null Ratio by Target Class",
            "Single-Feature Suspicious AUC (> 0.95) Flag",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="BNK-ANG-06",
        title="Decile Lift, Kolmogorov-Smirnov (KS) Separation & Basel ECL Impact",
        business_question=(
            "How effectively does the risk ranking concentrate defaults/fraud into the top risk deciles, and what is the "
            "resulting Expected Credit Loss (`ECL = PD * LGD * EAD`) across portfolio segments?"
        ),
        methodology=(
            "Rank out-of-fold predictions into 10 equal-sized deciles (and top 1%/4% tails); compute cumulative % of "
            "bads captured vs cumulative % of goods, locate maximum Kolmogorov-Smirnov separation `KS = max|CumBad% - CumGood%|`, "
            "and weight predicted PD by EAD and LGD."
        ),
        statistical_or_domain_checks=[
            "Verify strict monotonic decrease of observed bad rate from Decile 1 (highest risk) to Decile 10 (lowest risk).",
            "Evaluate Precision-Recall AUC (PR-AUC) and top-K% capture rate for imbalanced fraud/default portfolios.",
        ],
        key_metrics=[
            "Kolmogorov-Smirnov (KS) Statistic",
            "Top-Decile & Top-4% Default/Fraud Capture Rate (Lift)",
            "PR-AUC & Gini Coefficient",
            "Portfolio Expected Credit Loss (ECL) & Loss Rate %",
        ],
        priority=2,
    ),
]

# Quality gates for automated dataset validation
BANKING_QUALITY_GATES: list[QualityGate] = [
    QualityGate(
        gate_id="BNK-GATE-01",
        name="Target Leakage & Post-Default Column Gate",
        severity="blocker",
        check_description=(
            "Scans dataset schema for post-default or post-fraud workout columns (e.g., `charge_off_date`, "
            "`recovery_amount`, `collection_fee`, `write_off`, `foreclosure`, `settlement_amt`, `next_payment_status`, "
            "`fraud_confirmed_after_review`) that leak target outcomes."
        ),
        validation_logic=(
            "Fail if any column name matches post-event recovery/collection/charge-off/next-window tokens."
        ),
        remediation=(
            "Drop all post-default collection and recovery columns from PD/Fraud training features immediately; "
            "only permit them in conditional Stage-3 LGD workout models on already-defaulted accounts."
        ),
    ),
    QualityGate(
        gate_id="BNK-GATE-02",
        name="Non-Negative Principal, Credit Limit & Loan Amount Gate",
        severity="blocker",
        check_description=(
            "Verifies that loan principal, credit limit, EAD, or disbursement amount columns do not contain impossible "
            "negative values in sample rows or column samples."
        ),
        validation_logic=(
            "Inspect numeric values in `principal`, `credit_limit`, `loan_amount`, `limit`, `ead`, `disbursed` columns; "
            "fail if any observed value < 0."
        ),
        remediation=(
            "Quarantine or correct records with negative principal or credit limits; verify sign conventions for "
            "reversals/refunds before computing utilization (`balance / credit_limit`)."
        ),
    ),
    QualityGate(
        gate_id="BNK-GATE-03",
        name="Interest Rate & APR Bounds Sanity Gate",
        severity="warning",
        check_description=(
            "Checks whether interest rate / APR columns contain out-of-bounds values (< 0% or > 100% APR, or mixed "
            "decimal vs percentage scale)."
        ),
        validation_logic=(
            "Inspect numeric values in `interest_rate`, `apr`, `coupon`, `rate` columns; warn if values < 0 or > 100."
        ),
        remediation=(
            "Standardize all interest rates to a single unit (e.g., decimal 0.0-1.0 or percentage 0-100%) and cap/audit "
            "usury or data-entry outliers."
        ),
    ),
    QualityGate(
        gate_id="BNK-GATE-04",
        name="Key Risk & Bureau Field Completeness Gate",
        severity="warning",
        check_description=(
            "Audits null ratios across mandatory risk columns (DPD, utilization/balance, credit score/bureau, amount); "
            "flags high missingness (> 50% null_ratio)."
        ),
        validation_logic=(
            "Check `col.null_ratio > 0.50` across columns matching core banking risk drivers."
        ),
        remediation=(
            "Do not blindly drop or mean-impute thin-file bureau missingness: create explicit `_is_missing` binary flags, "
            "use separate missing bins in WoE, and leverage native GBDT NaN handling."
        ),
    ),
    QualityGate(
        gate_id="BNK-GATE-05",
        name="Severe Class Imbalance & Metric Alignment Gate",
        severity="warning",
        check_description=(
            "Inspects target/default/fraud indicator columns in sample data or metadata for severe class imbalance "
            "(minority event rate < 5% or all-zero sample) where ROC-AUC and accuracy can be misleading."
        ),
        validation_logic=(
            "Compute positive rate in target/default/fraud columns from `sample_rows` or `sample_values`; warn if "
            "event rate < 0.05 or > 0.95."
        ),
        remediation=(
            "Use StratifiedGroupKFold, optimize Precision-Recall AUC (PR-AUC), KS, or Top-4% Capture Rate (Amex metric), "
            "and calibrate probability thresholds via cost-sensitive expected loss matrices instead of 0.50 threshold."
        ),
    ),
    QualityGate(
        gate_id="BNK-GATE-06",
        name="Customer Entity GroupKFold & Out-of-Time Split Enforcement Gate",
        severity="info",
        check_description=(
            "Checks for customer/account entity identifiers and timestamps to enforce entity-grouped (`GroupKFold`) "
            "and chronologically ordered (`Out-of-Time`) validation splits."
        ),
        validation_logic=(
            "Verify presence of entity grouping key (`customer_id`, `account_id`, `card1`) and/or temporal index; "
            "detect duplicate entity IDs in `sample_rows` indicating longitudinal panel data."
        ),
        remediation=(
            "Mandate `StratifiedGroupKFold(groups=customer_id)` so multiple statements or transactions from the same "
            "customer never cross train/test boundaries, paired with an Out-of-Time (OOT) validation holdout."
        ),
    ),
    QualityGate(
        gate_id="BNK-GATE-07",
        name="ECOA / Regulation B Fair-Lending Protected-Class Gate",
        severity="warning",
        check_description=(
            "Detects ECOA/Reg B protected-class columns (race, sex/gender, marital status, religion, national origin) "
            "and their proxies (borrower age, zip/zip3/geography per the BISG methodology), then runs the "
            "adverse-impact-ratio (four-fifths) check when a protected attribute coexists with a binary target."
        ),
        validation_logic=(
            "Token-match schema columns against the ECOA prohibited-bases lexicon; compute per-group favorable-outcome "
            "rates and AIR = min(rate)/max(rate); fail when a prohibited-basis column is present, flag AIR < 0.80."
        ),
        remediation=(
            "Never feed prohibited-basis columns to credit models (12 CFR 1002.5); for age/geography proxies document "
            "business necessity and run AIR/standardized-mean-difference testing plus a less-discriminatory-alternative "
            "search; whatever the model architecture, adverse-action notices must state specific, accurate principal "
            "reasons (12 CFR 1002.9(b)(2); CFPB Circulars 2022-03 & 2023-03)."
        ),
    ),
]

# Competition-proven insights from Kaggle winning notebooks
BANKING_COMPETITION_INSIGHTS: list[CompetitionInsight] = [
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle American Express (Amex) Default Prediction (1st Place & Grandmaster Solutions)",
        winning_technique=(
            "Group longitudinal monthly customer statements by `customer_id` and compute `last`, `first`, `mean`, `std`, "
            "`min`, `max` aggregations, supplemented by `last - mean` deltas, `last / mean` trajectory ratios, "
            "and 'after-pay' features (`balance - payment`, `payment / balance_lag1`), plus integer-recovered normalized features."
        ),
        when_to_apply=(
            "Any panel credit card, revolving line, or commercial loan dataset with multiple historical statements per borrower."
        ),
        anti_pattern_to_avoid=(
            "Training solely on the final snapshot statement (loses balance run-up velocity) or splitting statements "
            "randomly without grouping by `customer_id`."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle Home Credit Default Risk (1st-5th Place Winning Solutions)",
        winning_technique=(
            "Engineer installment repayment behavior lags (`DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT` for days past due and "
            "early payment habits), underpayment differences (`AMT_PAYMENT - AMT_INSTALMENT`), cross-bureau composite "
            "ratios/products of external credit scores (`EXT_SOURCE_1/2/3`), credit-to-annuity ratio (`AMT_CREDIT / AMT_ANNUITY` "
            "= implied loan tenure), and annuity-to-income payment burden."
        ),
        when_to_apply=(
            "Consumer mortgage, auto, BNPL, and personal loan underwriting with external credit bureau and historical installment tables."
        ),
        anti_pattern_to_avoid=(
            "Blindly mean-imputing missing `EXT_SOURCE` bureau scores or flattening relational bureau histories with "
            "simple unweighted averages instead of recency-weighted (last 6m/12m/24m) aggregations."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle IEEE-CIS Fraud Detection (1st Place Solution by Chris Deotte & Konstantin Yakovlev)",
        winning_technique=(
            "Reconstruct latent client/cardholder `UID` across transactions using `card1 + addr1 + floor(TransactionDay - D1)`, "
            "then compute UID-level aggregations (`mean`/`std` of `TransactionAmt`, `C1-C14`, `D1-D15`), frequency encoding, "
            "time-since-last-transaction velocity, cents precision extraction, and strict time-block validation (`GroupKFold` by month)."
        ),
        when_to_apply=(
            "Card-not-present payment fraud, account takeover (ATO), wire fraud, and AML transaction monitoring where "
            "fraudsters rotate cards or session tokens."
        ),
        anti_pattern_to_avoid=(
            "Treating each transaction row as independent or encoding raw `TransactionDT` / `card1` directly, which "
            "causes severe temporal overfitting and fails on unseen cards in production."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Basel III / SR 26-2 Regulatory Scorecard & IFRS 9 Expected Credit Loss Standard (supersedes SR 11-7)",
        winning_technique=(
            "Monotonic Weight of Evidence (WoE) binning with explicit missing-value buckets, Information Value (IV) "
            "feature selection (Siddiqi bands 0.02/0.1/0.3; the IV > 0.5 ceiling is a community convention, not in "
            "Siddiqi's bands - investigate for leakage, never auto-reject), conventional PSI drift bands (Lewis 1994: "
            "PSI < 0.10 stable, 0.10-0.25 investigate, >= 0.25 major shift - 'rules of thumb, not definitive', "
            "reported with n, bin count, and a chi-square-scaled p-value), Brier/reliability "
            "PD calibration testing, and Expected Credit Loss decomposition (`ECL = PD * LGD * EAD`)."
        ),
        when_to_apply=(
            "Regulated banking credit risk scorecards, capital adequacy stress testing, and production model monitoring."
        ),
        anti_pattern_to_avoid=(
            "Deploying uncalibrated raw GBDT logits as PD probabilities or keeping features with IV > 0.50 without "
            "auditing for post-default collection leakage."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="ECOA Regulation B, 12 CFR 1002.9 (adverse-action specific reasons; CFPB Circulars 2022-03 / 2023-03 withdrawn 2025-05-12)",
        winning_technique=(
            "Treat adverse-action explainability as a hard model requirement: every denial must surface specific, "
            "accurate principal-reason codes (top adverse features per applicant; the 1002.9(b)(2) duty survives the "
            "circulars' withdrawal). Screen outcome disparities with the adverse-impact ratio - an EEOC employment-law "
            "screening convention (UGESP 29 CFR 1607.4(D)), NOT a lending legal threshold - and standardized mean "
            "difference, always reported with group counts and significance (Fisher exact), never as a ratio-only "
            "pass/fail. The Reg B effects test was removed (final rule 2026-04-22, effective 2026-07-21), so record "
            "the jurisdiction (US-ECOA / US-FHA / state / EU) - disparate impact survives under the FHA (mortgage), "
            "state law, and EU/UK regimes - and keep the less-discriminatory-alternative search and BISG proxy "
            "testing where demographics are absent; intentional proxy use remains disparate treatment."
        ),
        when_to_apply=(
            "Any regulated credit decisioning model - complexity or AI architecture is explicitly no exemption."
        ),
        anti_pattern_to_avoid=(
            "Feeding zip/geography or age columns into credit models without documented business necessity, emitting "
            "boilerplate sample-form reason codes that do not match the model's actual principal reasons, or "
            "declaring 'AIR >= 0.8 = compliant' off a bare ratio (employment-law screen misapplied as a lending "
            "legal threshold)."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="FinCEN SAR FAQs (Oct 2025) & Everest Group AML Transaction-Monitoring Benchmarks",
        winning_technique=(
            "Aggregate per-originator rolling 7-day (and multi-institution) sums to catch structuring in ANY amounts - "
            "not just single rows in the [$8k, $10k) CTR-proximity band - and evaluate monitoring at fixed alert budgets: "
            "top-K% capture, value detection rate (dollar-weighted recall), and alert-to-SAR conversion, backtested "
            "out-of-time."
        ),
        when_to_apply=(
            "Wire/card AML surveillance, smurfing typologies, and any alert-generation model facing investigation-capacity limits."
        ),
        anti_pattern_to_avoid=(
            "Tuning to row-level threshold proximity alone (misses 3x$4k multi-day smurfing) or optimizing accuracy on "
            "high-false-positive alert streams (commonly cited 90-98%, provenance unclear) instead of capture at the "
            "operating alert budget."
        ),
    ),
]
