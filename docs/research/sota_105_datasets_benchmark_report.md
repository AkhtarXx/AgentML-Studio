# State-of-the-Art (SOTA) 105 High-Industry Datasets Benchmark Report

> **Purpose**: Comprehensive evaluation scorecard for the **Multi-Industry AI Agent Data Analysis Harness** tested across **105 distinct real-world industry dataset archetypes (`15 datasets x 7 industries`)**, combining domain-specific competition diagnostics (`compute_real_data_findings`) with the universal zero-dependency **SOTA Statistical & Structural Diagnostics Engine** (`libs/harness_core/sota_stats.py`).

---

## 1. Benchmark Architecture & SOTA Upgrades

### 1.1 Universal SOTA Statistical & Structural Diagnostics (`libs/harness_core/sota_stats.py`)
In addition to each industry harness's specialized quantitative diagnostics, `BaseIndustryHarness.build_harness_payload()` now invokes `compute_sota_statistical_findings(profile, sample_rows)` to guarantee deep quantitative inspection across any dataset schema:
1. **Cross-Feature Collinearity & Target Correlation / Leakage Scanner (`sota_stat_correlations`)**:
   - Computes exact Pearson linear correlation ($r$) and Spearman rank correlation across numeric columns.
   - Flags features with $|r| > 0.92$ against any target column as **Target Leakage Candidates**, and feature pairs with $|r| > 0.95$ as **Multicollinearity / Redundant Feature Warnings**.
2. **Parametric & Non-Parametric Distribution Skewness ($\gamma_1$), Excess Kurtosis ($\gamma_2$) & Transform Recommender (`sota_stat_distribution_skew`)**:
   - Computes sample skewness ($\gamma_1$), excess kurtosis ($\gamma_2$), and Interquartile Range ($\text{IQR}$) outlier ratios.
   - Recommends `log1p`, `Box-Cox`, or `Yeo-Johnson` power transforms when $|\gamma_1| > 1.5$ or heavy tails $\gamma_2 > 3.0$.
3. **Shannon Entropy ($H(X)$), High-Cardinality Surrogate Key & Zero-Variance Constant Scanner (`sota_stat_entropy_cardinality`)**:
   - Computes normalized Shannon entropy $H_{\text{norm}}(X) \in [0, 1]$ and flags zero-entropy constant columns ($H = 0$) or un-quarantined unique surrogate identifiers ($H_{\text{norm}} = 1.0, \text{unique\_count} = N$).

---

## 2. Executive Benchmark Scorecard (`105 / 105 Datasets`)

| Industry Harness | Dataset Count | Routing Accuracy | Sub-Domain Accuracy | Quality Gates Evaluated | Quantitative Findings (`len >= 2`) | Pass Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Banking & Financial Services (`banking`)** | 15 | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | **100%** |
| **2. E-Commerce & Retail (`ecommerce`)** | 15 | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | **100%** |
| **3. Accounting, Audit & Finance (`accounting`)** | 15 | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | **100%** |
| **4. Healthcare & Clinical Claims (`healthcare`)** | 15 | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | **100%** |
| **5. Time-Series & Forecasting (`timeseries`)** | 15 | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | **100%** |
| **6. Supply Chain & Manufacturing (`supply_chain`)** | 15 | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | **100%** |
| **7. HR, Workforce & People Analytics (`hr`)** | 15 | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | 15 / 15 (100%) | **100%** |
| **TOTAL (All 7 Harnesses)** | **105** | **105 / 105 (100%)** | **105 / 105 (100%)** | **105 / 105 (100%)** | **105 / 105 (100%)** | **100%** |

---

## 3. Detailed Catalog of All 105 Benchmarked Industry Datasets

### 3.1 Banking & Financial Services (15 Datasets — `BANKING_SOTA_DATASETS`)
| # | Dataset Archetype | Key Schema Columns | Target Sub-Domain | Core Quantitative Findings Verified |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Amex Credit Default** | `customer_ID`, `S_2`, `P_2`, `D_39`, `B_1`, `S_3`, `target` | `credit_risk_and_default` | WoE/IV screening, utilization (`B_1 > 0.85`), default rate |
| 2 | **Home Credit Default Risk** | `SK_ID_CURR`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_INCOME_TOTAL`, `EXT_SOURCE_1`, `DAYS_BIRTH`, `TARGET` | `credit_risk_and_default` | Payment burden (`AMT_ANNUITY / AMT_INCOME_TOTAL > 40%`), WoE/IV |
| 3 | **IEEE-CIS Card Fraud** | `TransactionID`, `TransactionDT`, `TransactionAmt`, `ProductCD`, `card1`, `addr1`, `C1`, `D1`, `isFraud` | `transaction_fraud_and_aml` | Composite `UID` (`card1_addr1`) velocity, amount $Z$-score, fraud rate |
| 4 | **LendingClub P2P Loans** | `loan_amnt`, `int_rate`, `installment`, `grade`, `dti`, `fico_range_low`, `recoveries`, `loan_status` | `credit_risk_and_default` | Post-default `recoveries` leakage blocker, DTI/FICO risk segmentation |
| 5 | **German Credit Statlog** | `checking_status`, `duration_months`, `credit_history`, `credit_amount`, `savings_status`, `installment_rate`, `credit_risk` | `credit_risk_and_default` | Feature IV separation, credit duration & installment burden |
| 6 | **Give Me Some Credit** | `RevolvingUtilizationOfUnsecuredLines`, `age`, `NumberOfTime30_59DaysPastDueNotWorse`, `DebtRatio`, `MonthlyIncome`, `NumberOfTimes90DaysLate`, `SeriousDlqin2yrs` | `credit_risk_and_default` | Utilization $>85\%$ distress, 90+ DPD delinquency roll-rate |
| 7 | **Taiwan Credit Card Default** | `LIMIT_BAL`, `PAY_0`, `PAY_2`, `BILL_AMT1`, `BILL_AMT2`, `PAY_AMT1`, `default_payment_next_month` | `credit_risk_and_default` | Utilization (`BILL_AMT1 / LIMIT_BAL`), after-pay ratio, default rate |
| 8 | **European Cardholder PCA Fraud** | `Time`, `V1`, `V2`, `V3`, `V4`, `V14`, `V17`, `Amount`, `Class` | `transaction_fraud_and_aml` | Extreme class imbalance PR-AUC mandate, PCA `V14`/`V17` IV separation |
| 9 | **SWIFT Wire AML & Structuring** | `wire_id`, `remitter_bic`, `beneficiary_bic`, `jurisdiction_risk_score`, `wire_amount_usd`, `pep_flag`, `sar_filed`, `structuring_alert` | `transaction_fraud_and_aml` | CTR structuring band (`[$8,000, $10,000)`), `sar_filed` leakage check |
| 10 | **Basel III Corporate Loan Book** | `obligor_id`, `internal_rating`, `pd_1yr`, `lgd_downturn`, `ead_drawn`, `undrawn_commitment`, `rwa`, `ifrs9_stage` | `credit_risk_and_default` | Exact portfolio Expected Loss ($\text{EL} = \sum \text{PD} \times \text{LGD} \times \text{EAD}$) |
| 11 | **Mortgage MBS Prepayment** | `loan_seq_num`, `orig_upb`, `curr_upb`, `orig_interest_rate`, `ltv`, `cltv`, `fico_orig`, `prepayment_penalty_flag`, `zero_bal_code` | `loan_portfolio_and_deposits` | LTV/CLTV leverage scan, UPB paydown & prepayment risk |
| 12 | **Retail CASA Deposit Churn & NIM** | `account_id`, `casa_balance`, `term_deposit_balance`, `net_interest_margin_bps`, `rate_sensitivity_beta`, `outflow_30d_pct`, `deposit_churn_flag` | `loan_portfolio_and_deposits` | NIM compression, 30-day deposit outflow velocity, churn rate |
| 13 | **Auto Loan Collateral Repossession** | `loan_id`, `vin_hash`, `vehicle_book_value`, `ltv_pct`, `days_past_due`, `repo_date`, `auction_proceeds`, `charged_off` | `credit_risk_and_default` | Post-event `repo_date`/`auction_proceeds` leakage blocker, 90+ DPD NPL |
| 14 | **PaySim Mobile Money Fraud** | `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud` | `transaction_fraud_and_aml` | Account draining delta (`oldbalanceOrg - newbalanceOrig`), fraud velocity |
| 15 | **Commercial SME Overdraft & NPL** | `sme_customer_id`, `overdraft_limit`, `drawn_balance`, `ebitda_interest_coverage`, `days_overdrawn`, `collateral_haircut_pct`, `npl_default_flag` | `credit_risk_and_default` | Overdraft utilization (`drawn_balance / overdraft_limit`), NPL rate |

---

### 3.2 E-Commerce, Retail & Customer Lifecycle (15 Datasets — `ECOMMERCE_SOTA_DATASETS`)
| # | Dataset Archetype | Key Schema Columns | Target Sub-Domain | Core Quantitative Findings Verified |
| :---: | :--- | :--- | :--- | :--- |
| 16 | **Olist Marketplace Orders** | `order_id`, `customer_unique_id`, `order_status`, `order_purchase_timestamp`, `order_delivered_customer_date`, `order_estimated_delivery_date`, `payment_value`, `review_score` | `merchandising_basket_and_conversion_funnel` | SLA delivery delay CSAT cliff, Gross-to-Net GMV erosion |
| 17 | **Instacart Basket Reorder** | `order_id`, `user_id`, `order_number`, `order_dow`, `order_hour_of_day`, `days_since_prior_order`, `product_id`, `add_to_cart_order`, `reordered` | `merchandising_basket_and_conversion_funnel` | Repeat reorder rate %, inter-order cadence, basket position |
| 18 | **H&M Fashion Transactions** | `t_dat`, `customer_id`, `article_id`, `price`, `sales_channel_id`, `product_group_name`, `age` | `customer_retention_clv_and_rfm` | Repeat customer concentration, AOV, channel mix |
| 19 | **Google Analytics GStore Revenue** | `fullVisitorId`, `visitNumber`, `channelGrouping`, `device_browser`, `totals_pageviews`, `totals_timeOnSite`, `totals_transactionRevenue` | `customer_retention_clv_and_rfm` | Revenue skewness (`log1p` hurdle CLV), session velocity |
| 20 | **UCI Online Retail II RFM** | `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country` | `customer_retention_clv_and_rfm` | Negative cancellation quantity audit, RFM repeat share, AOV |
| 21 | **Checkout A/B Experiment SRM & CUPED** | `experiment_id`, `user_id`, `variant`, `pre_exp_gmv_30d`, `converted`, `order_gmv`, `refund_amount` | `experimentation_ab_testing_and_promotions` | Exact Pearson $\chi^2$ SRM statistic & p-value, treatment lift |
| 22 | **Shopify D2C Subscription Cohort** | `subscriber_id`, `subscription_plan`, `first_order_date`, `mrr_usd`, `cac_usd`, `ltv_realized`, `discount_code`, `churned_subscriber` | `customer_retention_clv_and_rfm` | LTV:CAC ratio, MRR retention, churn rate |
| 23 | **Amazon Marketplace Seller Buy-Box** | `asin`, `seller_id`, `glance_views`, `buy_box_win_pct`, `unit_session_percentage`, `ordered_product_sales`, `return_rate_pct` | `merchandising_basket_and_conversion_funnel` | Buy-Box conversion elasticity, return erosion |
| 24 | **Sponsored Ads CTR & ROAS Attribution** | `campaign_id`, `ad_group_id`, `user_cookie_id`, `ad_spend_usd`, `impressions`, `clicks`, `add_to_cart_events`, `attributed_gmv_7d`, `roas` | `experimentation_ab_testing_and_promotions` | ROAS efficiency, ad funnel click-to-cart drop-off |
| 25 | **Retail Promo Price Elasticity** | `sku_id`, `category_name`, `regular_price`, `promo_price`, `discount_depth_pct`, `endcap_display_flag`, `units_sold`, `gross_margin_usd` | `experimentation_ab_testing_and_promotions` | Promotional discount depth vs unit lift & margin impact |
| 26 | **Cart Abandonment Checkout Funnel** | `session_id`, `customer_id`, `pdp_views`, `add_to_cart_count`, `checkout_started`, `payment_submitted`, `order_completed`, `cart_value_usd` | `merchandising_basket_and_conversion_funnel` | Stage-by-stage cart abandonment rate, AOV |
| 27 | **Return Abuse & Wardrobing Fraud** | `rma_id`, `order_id`, `customer_id`, `item_category`, `order_gmv`, `refund_claimed_usd`, `days_to_return`, `historical_return_ratio`, `wardrobing_fraud_flag` | `customer_retention_clv_and_rfm` | Gross-to-Net refund erosion %, serial returner ratio |
| 28 | **Loyalty Tier & Points Redemption CLV** | `loyalty_member_id`, `tier_level`, `recency_days`, `purchase_frequency_12m`, `monetary_spend_12m`, `points_redeemed`, `predicted_clv_12m` | `customer_retention_clv_and_rfm` | RFM tier concentration, 12-month CLV distribution |
| 29 | **Multi-Touch CAC & Payback Attribution** | `customer_id`, `first_touch_utm`, `last_touch_utm`, `marketing_touches`, `cac_spend_usd`, `first_order_gmv`, `repeat_gmv_90d`, `net_contribution_usd` | `customer_retention_clv_and_rfm` | CAC payback ratio, 90-day repeat GMV expansion |
| 30 | **Flash Sale Drop Queue Conversion** | `flash_sale_id`, `user_id`, `queue_wait_seconds`, `cart_size`, `sku_unit_price`, `checkout_latency_ms`, `payment_declined_flag`, `purchased_gmv` | `merchandising_basket_and_conversion_funnel` | Queue latency drop-off, payment decline GMV loss |

---

### 3.3 Accounting, Audit & Corporate Finance (15 Datasets — `ACCOUNTING_SOTA_DATASETS`)
| # | Dataset Archetype | Key Schema Columns | Target Sub-Domain | Core Quantitative Findings Verified |
| :---: | :--- | :--- | :--- | :--- |
| 31 | **SAP FI `BKPF`/`BSEG` GL** | `BUKRS`, `BELNR`, `GJAHR`, `BLDAT`, `BUDAT`, `USNAM`, `HKONT`, `SHKZG`, `DMBTR`, `WRBTR`, `WAERS` | `general_ledger_and_journal_audit` | SAP `SHKZG` (`S`/`H`) double-entry tie-out, Benford MAD, cut-off lag |
| 32 | **Oracle EBS General Ledger** | `JE_HEADER_ID`, `JE_LINE_NUM`, `LEDGER_ID`, `PERIOD_NAME`, `CODE_COMBINATION_ID`, `ENTERED_DR`, `ENTERED_CR`, `CREATED_BY`, `APPROVED_BY` | `general_ledger_and_journal_audit` | Voucher balance check, SoD (`CREATED_BY == APPROVED_BY`) audit |
| 33 | **NetSuite Multi-Subsidiary Journal** | `tranid`, `trandate`, `postingperiod`, `subsidiary`, `gl_account_no`, `debit_amount`, `credit_amount`, `currency`, `exchange_rate` | `general_ledger_and_journal_audit` | Multi-currency FX normalization check, double-entry tie-out |
| 34 | **QuickBooks SMB Ledger** | `TxnID`, `TxnType`, `TxnDate`, `RefNumber`, `AccountRef`, `DebitAmt`, `CreditAmt`, `RunningBalance` | `general_ledger_and_journal_audit` | Debit vs Credit balance check, round-number & Benford MAD |
| 35 | **AP Three-Way Match & Duplicate Invoices** | `voucher_id`, `po_number`, `grn_number`, `invoice_number`, `vendor_id`, `invoice_date`, `po_amount`, `grn_amount`, `invoice_amount` | `accounts_receivable_payable_and_reconciliation` | Duplicate invoice cluster scan, PO vs GRN vs Invoice 3-way match |
| 36 | **AR Aging & CECL Bad Debt Provision** | `customer_id`, `invoice_id`, `invoice_date`, `due_date`, `open_ar_balance`, `aging_0_30`, `aging_31_60`, `aging_61_90`, `aging_90_plus`, `bad_debt_reserve` | `accounts_receivable_payable_and_reconciliation` | 90+ DPD aging concentration, CECL reserve adequacy |
| 37 | **Corporate T&E Forensic Audit** | `expense_report_id`, `employee_id`, `approver_id`, `merchant_name`, `expense_date`, `posting_date`, `debit_expense_amt`, `approval_threshold`, `receipt_attached` | `general_ledger_and_journal_audit` | Sub-threshold approval splitting, SoD self-approval, weekend claims |
| 38 | **Trial Balance & Intercompany Consolidation** | `entity_code`, `gl_account`, `coa_category`, `opening_balance`, `period_debit`, `period_credit`, `ending_balance`, `intercompany_flag` | `financial_statements_and_working_capital` | Trial Balance tie-out ($\sum \text{DR} = \sum \text{CR}$), roll-forward check |
| 39 | **Bank-to-Book Cash Reconciliation** | `recon_line_id`, `gl_cash_account`, `bank_stmt_date`, `gl_posting_date`, `bank_stmt_amount`, `gl_book_amount`, `deposit_in_transit`, `outstanding_check`, `reconciling_variance` | `accounts_receivable_payable_and_reconciliation` | Unreconciled cash variance, cut-off lag |
| 40 | **Fixed Asset Register & Depreciation** | `asset_id`, `gl_asset_account`, `acquisition_date`, `historical_cost_debit`, `accumulated_depreciation_credit`, `useful_life_months`, `monthly_depreciation_expense`, `net_book_value` | `financial_statements_and_working_capital` | Cost minus accumulated depreciation NBV tie-out |
| 41 | **Beneish M-Score & SEC Accrual Quality** | `company_cik`, `fiscal_period`, `dsri`, `gmi`, `aqi`, `sgi`, `depi`, `sgai`, `lvgi`, `tata`, `net_income`, `operating_cash_flow`, `beneish_m_score` | `financial_statements_and_working_capital` | Beneish $M$-Score ($> -1.78$ manipulation alert), Sloan accrual divergence |
| 42 | **ASC 606 Revenue Recognition Rollforward** | `contract_id`, `gl_revenue_account`, `invoice_date`, `posting_date`, `billed_deferred_revenue_cr`, `recognized_revenue_cr`, `contract_asset_dr`, `ssp_allocation` | `financial_statements_and_working_capital` | Deferred revenue roll-forward & period-end cut-off audit |
| 43 | **Payroll Clearing GL & Ghost Employee Audit** | `payroll_voucher_id`, `employee_no`, `gl_payroll_account`, `posting_date`, `gross_pay_debit`, `tax_withholding_credit`, `net_pay_credit`, `created_by`, `approved_by` | `general_ledger_and_journal_audit` | Gross-to-Net payroll clearing tie-out, SoD violation check |
| 44 | **Intercompany Transfer Pricing Ledger** | `ic_voucher_id`, `sender_entity`, `receiver_entity`, `gl_ic_account`, `transaction_currency`, `fx_rate`, `sender_debit_usd`, `receiver_credit_usd`, `markup_pct` | `financial_statements_and_working_capital` | Intercompany elimination imbalance (`sender_debit != receiver_credit`) |
| 45 | **Procurement P-Card Benford Audit Ledger** | `pcard_voucher_id`, `gl_cost_center`, `vendor_id`, `effective_date`, `posting_date`, `debit_amount`, `credit_amount`, `created_by`, `approved_by` | `general_ledger_and_journal_audit` | Sub-threshold P-Card split transactions (`$4,900-$4,999`), Benford MAD |

---

### 3.4 Healthcare, Clinical & Medical Claims (15 Datasets — `HEALTHCARE_SOTA_DATASETS`)
| # | Dataset Archetype | Key Schema Columns | Target Sub-Domain | Core Quantitative Findings Verified |
| :---: | :--- | :--- | :--- | :--- |
| 46 | **PhysioNet ICU Early Sepsis** | `patient_id`, `ICULOS`, `HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`, `Lactate`, `WBC`, `Creatinine`, `SepsisLabel` | `icu_telemetry_and_sepsis_deterioration` | Shock Index ($\text{HR}/\text{SBP} \ge 0.90$), Informative Missingness lab order rates |
| 47 | **MIMIC-IV 30-Day Hospital Readmission** | `subject_id`, `hadm_id`, `admittime`, `dischtime`, `charlson_comorbidity_index`, `lace_score`, `los_days`, `ed_visits_6m`, `readmission_30d` | `clinical_outcomes_and_readmission` | Longitudinal patient encounter overlap, LACE/Charlson readmission rate |
| 48 | **eICU APACHE-IV & SOFA Critical Care** | `patientunitstayid`, `subject_id`, `apache_iv_score`, `sofa_score`, `gcs_score`, `HR`, `SBP`, `DBP`, `O2Sat`, `hospital_expire_flag` | `icu_telemetry_and_sepsis_deterioration` | Hemodynamic Shock Index, hypoxia/hypotension scan, patient overlap |
| 49 | **CMS Medicare Part B Provider Upcoding** | `claim_id`, `patient_id`, `npi`, `hcpcs_code`, `cpt_code`, `billed_amount`, `allowed_amount`, `paid_amount`, `upcoding_flag` | `medical_claims_and_billing_integrity` | `Allowed > Billed` adjudication violation, CPT `99215`/`99291` upcoding share |
| 50 | **Inpatient MS-DRG Severity & Claims Audit** | `claim_id`, `patient_id`, `attending_npi`, `drg_code`, `icd10_principal_dx`, `los_days`, `billed_amount`, `allowed_amount`, `paid_amount` | `medical_claims_and_billing_integrity` | Billed-to-allowed markup ratio, DRG upcoding audit |
| 51 | **Oncology Kaplan-Meier & Cox Clinical Trial** | `patient_id`, `encounter_id`, `treatment_arm`, `ecog_status`, `tumor_stage`, `survival_months`, `event_death_flag`, `censored_flag`, `Lactate`, `WBC` | `clinical_outcomes_and_readmission` | Right-censoring survival check, informative biomarker ordering |
| 52 | **Pharmacy PBM Opioid MME Claims** | `rx_claim_id`, `patient_id`, `prescriber_npi`, `ndc_code`, `days_supply`, `daily_mme_dose`, `billed_amount`, `allowed_amount`, `paid_amount` | `medical_claims_and_billing_integrity` | PBM claim ceiling check, high-MME opioid utilization |
| 53 | **Emergency Department (ED) Triage & Acuity** | `encounter_id`, `patient_id`, `esi_triage_level`, `door_to_doc_min`, `HR`, `SBP`, `DBP`, `Resp`, `O2Sat`, `Temp`, `lwbs_outcome` | `icu_telemetry_and_sepsis_deterioration` | Shock Index & qSOFA/NEWS2 vital instability at ED triage |
| 54 | **Chronic Kidney Disease (CKD) Longitudinal EHR** | `patient_id`, `encounter_id`, `egfr_value`, `Creatinine`, `uacr_mg_g`, `hba1c_pct`, `SBP`, `DBP`, `esrd_outcome` | `clinical_outcomes_and_readmission` | Longitudinal multi-encounter patient `GroupKFold` overlap, renal lab ordering |
| 55 | **NSQIP Surgical Site Infection Perioperative** | `case_id`, `patient_id`, `cpt_code`, `icd10_code`, `asa_class`, `operative_duration_min`, `HR`, `SBP`, `WBC`, `Lactate`, `ssi_30d_outcome` | `clinical_outcomes_and_readmission` | Perioperative hemodynamic Shock Index, post-op WBC/Lactate order frequency |
| 56 | **Behavioral Health PHQ-9 & Crisis Readmission** | `encounter_id`, `patient_id`, `icd10_dx`, `intake_phq9_score`, `followup_phq9_score`, `gad7_score`, `los_days`, `readmission_30d` | `clinical_outcomes_and_readmission` | Repeated crisis encounter overlap (`GroupKFold`), 30-day readmission rate |
| 57 | **Radiology AI Critical Finding & Turnaround** | `accession_id`, `patient_id`, `encounter_id`, `cpt_code`, `modality_ct_mri`, `ai_critical_prob`, `read_turnaround_min`, `critical_outcome_flag` | `clinical_outcomes_and_readmission` | Patient encounter overlap, turnaround distribution skewness |
| 58 | **NICU Neonatal Sepsis & Vital Surveillance** | `patient_id`, `icustay_id`, `gestational_age_weeks`, `birth_weight_g`, `HR`, `O2Sat`, `Temp`, `Resp`, `WBC`, `Lactate`, `SepsisLabel` | `icu_telemetry_and_sepsis_deterioration` | Neonatal hypoxia/tachypnea vital alerts, Sepsis lab ordering cadence |
| 59 | **Skilled Nursing (SNF) OASIS 30-Day Readmission** | `episode_id`, `patient_id`, `hadm_id`, `charlson_index`, `lace_score`, `adl_score`, `fall_risk_score`, `los_days`, `readmission_30d` | `clinical_outcomes_and_readmission` | Longitudinal SNF patient overlap, LACE/Charlson readmission risk |
| 60 | **Clinical Lab Hemolysis & Critical Troponin** | `specimen_id`, `patient_id`, `encounter_id`, `Troponin`, `Lactate`, `Creatinine`, `WBC`, `potassium_mmol`, `hemolysis_index`, `critical_outcome` | `icu_telemetry_and_sepsis_deterioration` | High-acuity biomarker informative missingness (`Troponin`/`Lactate`), patient overlap |

---

### 3.5 Time-Series & Forecasting (15 Datasets — `TIMESERIES_SOTA_DATASETS`)
| # | Dataset Archetype | Key Schema Columns | Target Sub-Domain | Core Quantitative Findings Verified |
| :---: | :--- | :--- | :--- | :--- |
| 61 | **M5 Walmart Demand Forecasting** | `item_id`, `dept_id`, `cat_id`, `store_id`, `timestamp`, `wm_yr_wk`, `sales`, `sell_price`, `snap_CA` | `demand_and_hierarchical_forecasting` | Syntetos-Boylan `ADI`/$CV^2$ intermittency & Tweedie $p=1.1$, temporal grid |
| 62 | **Rossmann Store Sales** | `Store`, `Date`, `DayOfWeek`, `Sales`, `Customers`, `Open`, `Promo`, `StateHoliday`, `SchoolHoliday` | `demand_and_hierarchical_forecasting` | Closed-store positive sales anomaly (`Open==0`), unlagged `Customers` leakage |
| 63 | **Corporación Favorita Grocery Forecasting** | `date`, `store_nbr`, `item_nbr`, `unit_sales`, `onpromotion`, `dcoilwtico`, `is_holiday` | `demand_and_hierarchical_forecasting` | Demand intermittency regime, oil price (`dcoilwtico`) lookahead check |
| 64 | **ASHRAE Building Energy Meter** | `building_id`, `meter_id`, `timestamp`, `meter_reading`, `air_temperature`, `dew_temperature`, `wind_speed` | `telemetry_iot_and_anomaly_detection` | Sensor zero-dropout regime, temporal grid regularity, split-half drift |
| 65 | **G-Research Crypto High-Frequency OHLCV** | `timestamp`, `Asset_ID`, `open`, `high`, `low`, `close`, `volume`, `vwap`, `target_return` | `macro_and_financial_timeseries` | Price level non-stationarity & lag-1 $\rho_1$, volatility clustering |
| 66 | **ERCOT Electricity Load & LMP Forecasting** | `timestamp`, `zone_id`, `load_mw`, `day_ahead_lmp`, `real_time_lmp`, `wind_gen_mw`, `temp_f`, `lag_24h_load` | `demand_and_hierarchical_forecasting` | $3.5\times\text{MAD}$ LMP price spike detection, grid regularity |
| 67 | **Wikipedia Web Traffic Page Views** | `series_id`, `date`, `views`, `rolling_mean_7`, `rolling_mean_28`, `lag_1`, `lag_7` | `demand_and_hierarchical_forecasting` | Heavy tail skewness (`log1p`), split-half mean/variance shift |
| 68 | **Industrial IoT Bearing Vibration Telemetry** | `sensor_id`, `timestamp`, `vibration_rms`, `kurtosis_val`, `spindle_rpm`, `temp_c`, `rolling_zscore` | `telemetry_iot_and_anomaly_detection` | Sampling jitter & gap audit, $3.5\times\text{MAD}$ vibration anomaly spikes |
| 69 | **Intermittent Spare Parts Demand** | `series_id`, `timestamp`, `demand_qty`, `lag_1_demand`, `rolling_4w_mean`, `is_holiday` | `demand_and_hierarchical_forecasting` | *Lumpy* / *Intermittent* Syntetos-Boylan classification (`ADI > 1.32`), MAPE blocker |
| 70 | **FRED Macroeconomic Yield Curve & CPI** | `date`, `series_id`, `ust_10y_yield`, `ust_2y_yield`, `term_spread`, `cpi_yoy`, `fed_funds_rate`, `lag_1m_cpi` | `macro_and_financial_timeseries` | Unit-root non-stationarity & high lag-1 autocorrelation $\rho_1$ |
| 71 | **Airline Monthly Passenger Traffic** | `route_series_id`, `date`, `pax_volume`, `seasonal_index`, `lag_12m_pax`, `rolling_3m_pax`, `jet_fuel_price` | `demand_and_hierarchical_forecasting` | Multiplicative trend/variance scaling (`log1p`), grid regularity |
| 72 | **Call Center Intraday 15-Min Arrival Volume** | `queue_series_id`, `timestamp`, `calls_offered`, `lag_96_calls`, `rolling_4_calls`, `aht_sec`, `is_holiday` | `demand_and_hierarchical_forecasting` | Intraday sub-hourly grid step $\Delta t$, zero-arrival night intervals |
| 73 | **Cloud Server CPU & Memory Telemetry Stream** | `host_sensor_id`, `timestamp`, `cpu_usage_pct`, `mem_usage_pct`, `disk_iops`, `rolling_std_cpu`, `lag_1_cpu` | `telemetry_iot_and_anomaly_detection` | Telemetry burst spike detection ($3.5\times\text{MAD}$), regime drift |
| 74 | **Agricultural Commodity Futures & Weather** | `contract_series_id`, `date`, `open_price`, `high_price`, `low_price`, `close_price`, `volume`, `rainfall_mm` | `macro_and_financial_timeseries` | Non-stationary price random walk vs log-return differencing |
| 75 | **Solar PV Inverter Irradiance & Power Forecast** | `inverter_sensor_id`, `timestamp`, `ac_power_kw`, `ghi_irradiance`, `module_temp_c`, `lag_1_power`, `rolling_6_power` | `telemetry_iot_and_anomaly_detection` | Nighttime zero-generation structural intermittency, sensor grid audit |

---

### 3.6 Supply Chain, Logistics & Manufacturing (15 Datasets — `SUPPLY_CHAIN_SOTA_DATASETS`)
| # | Dataset Archetype | Key Schema Columns | Target Sub-Domain | Core Quantitative Findings Verified |
| :---: | :--- | :--- | :--- | :--- |
| 76 | **Bosch Production Line Station-Path** | `Id`, `L0_S0_F0`, `L0_S0_D1`, `L3_S38_F3952`, `L3_S38_D3953`, `good_qty`, `scrap_qty`, `Response` | `manufacturing_quality_oee_and_predictive_maintenance` | First Pass Yield (FPY %) & scrap/defect rate calculation |
| 77 | **NASA C-MAPSS Turbofan RUL** | `unit_number`, `time_in_cycles`, `op_setting_1`, `op_setting_2`, `op_setting_3`, `s_2`, `s_3`, `s_4`, `s_11`, `rul` | `manufacturing_quality_oee_and_predictive_maintenance` | Piecewise-linear RUL cap ($>125$ cycles) detection, engine `GroupKFold` |
| 78 | **Multi-Echelon Warehouse Bullwhip** | `sku_id`, `warehouse_id`, `demand_qty`, `order_qty`, `on_hand_inventory`, `safety_stock`, `rop`, `lead_time_days` | `inventory_optimization_and_replenishment` | Bullwhip Ratio ($\text{Var}(O)/\text{Var}(D) > 1.15$), Stockout Censorship, Safety Stock |
| 79 | **Supplier Purchase Order (PO) & OTIF** | `po_number`, `vendor_id`, `sku_id`, `po_date`, `promised_date`, `grn_date`, `order_qty`, `received_qty`, `lead_time_days`, `otif_flag` | `logistics_otif_and_supplier_lead_time` | Empirical OTIF %, supplier lead-time $(\mu_{LT}, \sigma_{LT})$ |
| 80 | **Semiconductor Wafer Fab Yield & Scrap** | `lot_id`, `wafer_id`, `machine_id`, `chamber_pressure`, `metrology_cd_nm`, `good_qty`, `scrap_qty`, `oee_pct` | `manufacturing_quality_oee_and_predictive_maintenance` | Wafer scrap rate % & First Pass Yield, machine `GroupKFold` |
| 81 | **Cold-Chain Logistics Reefer Container** | `shipment_id`, `container_id`, `vendor_id`, `sku_id`, `po_date`, `grn_date`, `lead_time_days`, `excursion_temp_c`, `otif_flag`, `order_qty`, `demand_qty` | `logistics_otif_and_supplier_lead_time` | OTIF delivery reliability, lead-time variance & safety stock |
| 82 | **Automotive Tier-1 OEE & Machine Downtime** | `workcenter_machine_id`, `sku_id`, `planned_prod_min`, `downtime_min`, `good_qty`, `scrap_qty`, `oee_pct`, `on_hand_inventory` | `manufacturing_quality_oee_and_predictive_maintenance` | Scrap vs Good FPY %, stockout censorship check |
| 83 | **Freight Carrier Lane Lead-Time & OTIF** | `shipment_id`, `carrier_scac`, `warehouse_id`, `sku_id`, `po_date`, `promised_date`, `actual_delivery_date`, `lead_time_days`, `freight_cost_usd`, `otif_flag` | `logistics_otif_and_supplier_lead_time` | Carrier OTIF %, lead-time mean & standard deviation $(\mu_{LT}, \sigma_{LT})$ |
| 84 | **Bill-of-Materials (BOM) MRP & Shortage** | `parent_sku_id`, `component_sku_id`, `warehouse_id`, `bom_qty_per`, `uom`, `soh`, `moq`, `rop`, `lead_time_days`, `demand_qty`, `order_qty` | `inventory_optimization_and_replenishment` | Mixed UoM gate, stockout censorship (`soh == 0`), Bullwhip & Safety Stock |
| 85 | **Last-Mile Distribution Hub OTIF & Routing** | `manifest_id`, `warehouse_id`, `sku_id`, `promised_date`, `actual_delivery_date`, `lead_time_days`, `order_qty`, `demand_qty`, `otif_flag` | `logistics_otif_and_supplier_lead_time` | Hub OTIF %, stochastic safety stock & reorder point |
| 86 | **Chemical Batch Reactor Process Yield & Scrap** | `batch_id`, `reactor_machine_id`, `sku_id`, `catalyst_kg`, `reaction_temp_c`, `good_qty`, `scrap_qty`, `on_hand_inventory` | `manufacturing_quality_oee_and_predictive_maintenance` | Batch yield / scrap rate %, inventory censorship check |
| 87 | **Retail DC Pick-Pack-Ship Replenishment** | `wave_id`, `warehouse_id`, `sku_id`, `soh`, `rop`, `safety_stock`, `demand_qty`, `order_qty`, `lead_time_days`, `short_pick_qty` | `inventory_optimization_and_replenishment` | Stockout censorship (`soh == 0`), Bullwhip ratio, Safety Stock |
| 88 | **Aviation Rotable MRO Spare Parts Inventory** | `part_sku_id`, `depot_warehouse_id`, `unit_number`, `time_in_cycles`, `soh`, `rop`, `lead_time_days`, `demand_qty`, `order_qty`, `rul` | `inventory_optimization_and_replenishment` | Uncapped RUL ($>125$ cycles), stockout censorship, stochastic ROP |
| 89 | **Ocean Container Port Lead-Time & Demurrage** | `bl_shipment_id`, `vendor_id`, `warehouse_id`, `sku_id`, `po_date`, `promised_date`, `grn_date`, `lead_time_days`, `demurrage_days`, `order_qty`, `demand_qty`, `otif_flag` | `logistics_otif_and_supplier_lead_time` | Port lead-time volatility $\sigma_{LT}$, OTIF %, Safety Stock impact |
| 90 | **S&OP Consensus Replenishment & Inventory** | `sku_id`, `warehouse_id`, `soh`, `safety_stock`, `rop`, `moq`, `lead_time_days`, `demand_qty`, `order_qty`, `otif_flag` | `inventory_optimization_and_replenishment` | Bullwhip order amplification, stockout censorship, stochastic ROP |

---

### 3.7 HR, Workforce & People Analytics (15 Datasets — `HR_SOTA_DATASETS`)
| # | Dataset Archetype | Key Schema Columns | Target Sub-Domain | Core Quantitative Findings Verified |
| :---: | :--- | :--- | :--- | :--- |
| 91 | **IBM HR Attrition & Overtime** | `EmployeeNumber`, `Attrition`, `Department`, `JobLevel`, `MonthlyIncome`, `OverTime`, `PercentSalaryHike`, `YearsAtCompany`, `YearsInCurrentRole`, `Gender` | `attrition_retention_and_survival` | EEOC 80% DIR, Stagnation Ratio, Overtime Burnout Turnover Lift |
| 92 | **Workday Compensation Pay Equity** | `employee_id`, `manager_id`, `department`, `job_level`, `gender`, `ethnicity`, `base_salary`, `grade_midpoint`, `compa_ratio`, `performance_rating` | `compensation_pay_equity_and_rewards` | Compa-Ratio outliers ($<0.80$ / $>1.20$), gender/ethnicity pay gap % |
| 93 | **ATS Recruiting EEOC Hiring Funnel** | `candidate_id`, `requisition_id`, `department`, `job_level`, `gender`, `ethnicity`, `stage_onsite_pass`, `offer_extended`, `hired`, `salary_offered`, `grade_midpoint` | `talent_acquisition_and_workforce_productivity` | EEOC Four-Fifths ($80\%$) Disparate Impact Ratio (`DIR < 0.80`) on `hired` |
| 94 | **Workforce Absenteeism & Bradford Roster** | `employee_id`, `manager_id`, `department`, `years_at_company`, `years_in_current_role`, `absence_spells`, `absence_days`, `overtime`, `attrition` | `talent_acquisition_and_workforce_productivity` | Bradford Factor ($B = S^2 \times D \ge 200$), Stagnation & Overtime lift |
| 95 | **Sales Force Quota Attainment & Turnover** | `employee_id`, `manager_id`, `department`, `tenure_years`, `years_in_role`, `base_salary`, `grade_midpoint`, `quota_attainment_pct`, `overtime`, `attrition`, `gender` | `attrition_retention_and_survival` | EEOC DIR, Compa-Ratio, Stagnation & Overtime turnover lift |
| 96 | **Organizational Hierarchy, Span & 9-Box Talent** | `employee_id`, `manager_id`, `department`, `job_level`, `years_at_company`, `years_in_current_role`, `performance_rating`, `potential_score`, `promoted`, `gender`, `base_salary`, `grade_midpoint` | `talent_acquisition_and_workforce_productivity` | Promotion EEOC DIR, Manager Span-of-Control, Stagnation Ratio |
| 97 | **Employee Engagement eNPS & Burnout Pulse** | `employee_id`, `manager_id`, `department`, `enps_score`, `engagement_score`, `overtime`, `absence_spells`, `absence_days`, `years_at_company`, `years_in_current_role`, `attrition` | `attrition_retention_and_survival` | Bradford Factor ($S^2 \times D$), Overtime Burnout Attrition Lift |
| 98 | **L&D Reskilling & Internal Mobility Promotion** | `employee_id`, `manager_id`, `department`, `job_level`, `gender`, `years_at_company`, `years_in_current_role`, `training_hours`, `promoted`, `base_salary`, `grade_midpoint` | `talent_acquisition_and_workforce_productivity` | Internal promotion EEOC DIR, Role Stagnation Ratio, Compa-Ratio |
| 99 | **Executive RSU Vesting Cliff & Retention** | `employee_id`, `manager_id`, `department`, `job_level`, `gender`, `base_salary`, `grade_midpoint`, `unvested_equity_usd`, `years_at_company`, `years_in_current_role`, `attrition` | `compensation_pay_equity_and_rewards` | Compa-Ratio & pay gap audit, EEOC retention DIR, Stagnation Ratio |
| 100 | **Plant Safety Overtime Fatigue & Absenteeism** | `employee_id`, `manager_id`, `department`, `overtime`, `absence_spells`, `absence_days`, `years_at_company`, `years_in_current_role`, `safety_incident_flag`, `attrition` | `talent_acquisition_and_workforce_productivity` | Bradford Factor ($B \ge 200$), Overtime Fatigue Attrition Lift |
| 101 | **Call Center Agent Shrinkage & 90-Day Churn** | `employee_id`, `manager_id`, `department`, `hire_date`, `years_at_company`, `years_in_current_role`, `absence_spells`, `absence_days`, `overtime`, `attrition`, `gender` | `attrition_retention_and_survival` | Bradford Factor absenteeism, EEOC DIR, Overtime churn lift |
| 102 | **Software Engineering On-Call Burnout & Attrition** | `employee_id`, `manager_id`, `department`, `job_level`, `gender`, `base_salary`, `grade_midpoint`, `overtime`, `years_at_company`, `years_in_current_role`, `attrition` | `attrition_retention_and_survival` | On-call overtime burnout lift, Compa-Ratio, EEOC retention DIR |
| 103 | **DEI Annual Promotion & Merit Equity Audit** | `employee_id`, `manager_id`, `department`, `job_level`, `gender`, `ethnicity`, `base_salary`, `grade_midpoint`, `compa_ratio`, `promoted`, `merit_hike_pct` | `compensation_pay_equity_and_rewards` | EEOC 80% Promotion DIR across gender/ethnicity, Compa-Ratio pay gap |
| 104 | **Contingent Workforce & FTE Conversion** | `employee_id`, `manager_id`, `department`, `job_level`, `gender`, `base_salary`, `grade_midpoint`, `years_at_company`, `years_in_current_role`, `hired`, `overtime` | `talent_acquisition_and_workforce_productivity` | FTE conversion EEOC DIR, Compa-Ratio, Stagnation Ratio |
| 105 | **Post-Merger Integration (PMI) Workforce Retention** | `employee_id`, `manager_id`, `department`, `job_level`, `gender`, `base_salary`, `grade_midpoint`, `retention_bonus_usd`, `years_at_company`, `years_in_current_role`, `attrition` | `attrition_retention_and_survival` | PMI retention EEOC DIR, Compa-Ratio harmonization, Stagnation Ratio |
