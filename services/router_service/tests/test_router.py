"""Unit tests for the Domain Router Service, Dirty Data Profiler, SOTA Stats, and 105-Dataset Routing Matrix."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import parse_dirty_numeric, profile_tabular_data
from libs.harness_core.sota_stats import compute_sota_statistical_findings
from services.router_service.app import app
from services.router_service.classifier import DomainRouterClassifier, score_all_industries

client = TestClient(app)


def test_profiler_and_banking_routing() -> None:
    rows = [
        {
            "customer_id": "CUST_001",
            "loan_id": "LN_1001",
            "fico_score": 710,
            "days_past_due": 0,
            "credit_utilization": 0.31,
            "principal_amount": 25000.0,
            "interest_rate": 0.065,
            "is_default": 0,
        },
        {
            "customer_id": "CUST_002",
            "loan_id": "LN_1002",
            "fico_score": 580,
            "days_past_due": 64,
            "credit_utilization": 0.94,
            "principal_amount": 18000.0,
            "interest_rate": 0.145,
            "is_default": 1,
        },
    ]
    profile = profile_tabular_data("credit_portfolio_loans", rows)
    assert profile.row_count == 2
    assert profile.column_count == 8

    router = DomainRouterClassifier()
    decision = router.route(profile)
    assert decision.primary_industry == IndustryType.BANKING
    assert decision.confidence >= 0.60
    assert decision.scores["banking"] > decision.scores["accounting"]
    assert decision.scores["banking"] > decision.scores["timeseries"]


def test_accounting_routing() -> None:
    rows = [
        {
            "journal_id": "JE_2025_001",
            "gl_account": "1010-CASH",
            "posting_date": "2025-01-31",
            "debit_amount": 5000.0,
            "credit_amount": 0.0,
            "cost_center": "CC_100",
            "created_by": "u_alice",
            "approved_by": "u_bob",
        },
        {
            "journal_id": "JE_2025_001",
            "gl_account": "4000-REV",
            "posting_date": "2025-01-31",
            "debit_amount": 0.0,
            "credit_amount": 5000.0,
            "cost_center": "CC_100",
            "created_by": "u_alice",
            "approved_by": "u_bob",
        },
    ]
    profile = profile_tabular_data("general_ledger_postings", rows)
    scores = score_all_industries(profile)
    assert scores["accounting"] >= 0.70

    router = DomainRouterClassifier()
    decision = router.route(profile)
    assert decision.primary_industry == IndustryType.ACCOUNTING
    assert decision.confidence >= 0.70


def test_timeseries_routing() -> None:
    rows = [
        {
            "timestamp": "2025-01-01",
            "store_id": "S_01",
            "item_id": "ITM_99",
            "demand": 124.0,
            "is_holiday": False,
            "promo": 1,
        },
        {
            "timestamp": "2025-01-02",
            "store_id": "S_01",
            "item_id": "ITM_99",
            "demand": 98.0,
            "is_holiday": False,
            "promo": 0,
        },
    ]
    profile = profile_tabular_data("store_demand_forecast", rows)
    router = DomainRouterClassifier()
    decision = router.route(profile)
    assert decision.primary_industry == IndustryType.TIMESERIES
    assert decision.confidence >= 0.60


def test_ecommerce_healthcare_supply_chain_and_hr_routing() -> None:
    router = DomainRouterClassifier()

    ecom_profile = profile_tabular_data(
        "shop_checkout_funnel",
        [
            {"order_id": "O1", "cart_id": "C1", "session_id": "S1", "product_id": "P1", "gmv": 120.0, "ab_variant": "A"},
            {"order_id": "O2", "cart_id": "C2", "session_id": "S2", "product_id": "P2", "gmv": 85.0, "ab_variant": "B"},
        ],
    )
    assert router.route(ecom_profile).primary_industry == IndustryType.ECOMMERCE

    hc_profile = profile_tabular_data(
        "icu_clinical_encounters",
        [
            {"patient_id": "P1", "encounter_id": "E1", "icd10": "A41.9", "heart_rate": 110, "spo2": 94, "readmitted_30d": 1},
            {"patient_id": "P2", "encounter_id": "E2", "icd10": "I50.9", "heart_rate": 78, "spo2": 98, "readmitted_30d": 0},
        ],
    )
    assert router.route(hc_profile).primary_industry == IndustryType.HEALTHCARE

    sc_profile = profile_tabular_data(
        "warehouse_replenishment",
        [
            {"sku_id": "SKU1", "warehouse_id": "WH1", "on_hand_inventory": 40, "safety_stock": 25, "lead_time_days": 7, "otif_flag": 1},
            {"sku_id": "SKU2", "warehouse_id": "WH1", "on_hand_inventory": 0, "safety_stock": 30, "lead_time_days": 14, "otif_flag": 0},
        ],
    )
    assert router.route(sc_profile).primary_industry == IndustryType.SUPPLY_CHAIN

    hr_profile = profile_tabular_data(
        "workforce_attrition_roster",
        [
            {"employee_id": "E101", "job_level": "L4", "compa_ratio": 0.96, "tenure_months": 36, "attrition": 0, "bradford_factor": 45},
            {"employee_id": "E102", "job_level": "L3", "compa_ratio": 0.81, "tenure_months": 14, "attrition": 1, "bradford_factor": 210},
        ],
    )
    assert router.route(hr_profile).primary_industry == IndustryType.HR


def test_cross_industry_timestamp_disambiguation() -> None:
    """Verify transactional timestamps in non-TS domains do NOT cause TimeSeriesHarness to hijack routing."""
    router = DomainRouterClassifier()

    bank_ts = profile_tabular_data(
        "events_with_dates",
        [
            {"TransactionID": "T1", "TransactionDT": "2025-01-01 00:01:00", "TransactionAmt": 150.0, "card1": 1001, "isFraud": 0},
            {"TransactionID": "T2", "TransactionDT": "2025-01-01 00:02:00", "TransactionAmt": 980.0, "card1": 1002, "isFraud": 1},
        ],
    )
    assert router.route(bank_ts).primary_industry == IndustryType.BANKING

    sap_ts = profile_tabular_data(
        "sap_bkpf_bseg",
        [
            {"BUKRS": "1000", "BELNR": "9001", "HKONT": "001000", "BLDAT": "2025-01-10", "BUDAT": "2025-01-15", "SHKZG": "S", "DMBTR": 500.0},
            {"BUKRS": "1000", "BELNR": "9001", "HKONT": "004000", "BLDAT": "2025-01-10", "BUDAT": "2025-01-15", "SHKZG": "H", "DMBTR": 500.0},
        ],
    )
    assert router.route(sap_ts).primary_industry == IndustryType.ACCOUNTING

    olist_ts = profile_tabular_data(
        "olist_orders",
        [
            {
                "order_id": "O1",
                "order_purchase_timestamp": "2025-01-01 10:00:00",
                "order_delivered_customer_date": "2025-01-08 15:00:00",
                "order_estimated_delivery_date": "2025-01-05 00:00:00",
                "payment_value": 120.0,
                "review_score": 2,
            }
        ],
    )
    assert router.route(olist_ts).primary_industry == IndustryType.ECOMMERCE

    icu_ts = profile_tabular_data(
        "icu_chartevents",
        [
            {"subject_id": 101, "hadm_id": 201, "icustay_id": 301, "charttime": "2025-01-01 01:00:00", "HR": 115, "SBP": 92, "SepsisLabel": 1}
        ],
    )
    assert router.route(icu_ts).primary_industry == IndustryType.HEALTHCARE

    po_ts = profile_tabular_data(
        "purchase_order_receipts",
        [
            {"sku_id": "S1", "po_date": "2025-01-01", "grn_date": "2025-01-09", "promised_date": "2025-01-07", "soh": 0, "rop": 50}
        ],
    )
    assert router.route(po_ts).primary_industry == IndustryType.SUPPLY_CHAIN

    hr_ts = profile_tabular_data(
        "employee_lifecycle_dates",
        [
            {"EmployeeNumber": "E1", "hire_date": "2021-03-01", "termination_date": "2025-01-15", "MonthlyIncome": 8500, "Attrition": "Yes"}
        ],
    )
    assert router.route(hr_ts).primary_industry == IndustryType.HR


def test_all_105_sota_dataset_schemas_routing_accuracy() -> None:
    """Verify 100% routing accuracy across all 105 industry dataset schemas (15 per industry x 7 industries)."""
    router = DomainRouterClassifier()

    schema_matrix: dict[IndustryType, list[list[str]]] = {
        IndustryType.BANKING: [
            ["customer_ID", "S_2", "P_2", "D_39", "B_1", "S_3", "target"],
            ["SK_ID_CURR", "AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL", "EXT_SOURCE_1", "DAYS_BIRTH", "TARGET"],
            ["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "addr1", "C1", "D1", "isFraud"],
            ["loan_amnt", "int_rate", "installment", "grade", "dti", "fico_range_low", "recoveries", "loan_status"],
            ["checking_status", "duration_months", "credit_history", "credit_amount", "savings_status", "installment_rate", "credit_risk"],
            ["RevolvingUtilizationOfUnsecuredLines", "age", "NumberOfTime30_59DaysPastDueNotWorse", "DebtRatio", "MonthlyIncome", "NumberOfTimes90DaysLate", "SeriousDlqin2yrs"],
            ["LIMIT_BAL", "PAY_0", "PAY_2", "BILL_AMT1", "BILL_AMT2", "PAY_AMT1", "default_payment_next_month"],
            ["Time", "V1", "V2", "V3", "V4", "V14", "V17", "Amount", "Class"],
            ["wire_id", "remitter_bic", "beneficiary_bic", "jurisdiction_risk_score", "wire_amount_usd", "pep_flag", "sar_filed", "structuring_alert"],
            ["obligor_id", "internal_rating", "pd_1yr", "lgd_downturn", "ead_drawn", "undrawn_commitment", "rwa", "ifrs9_stage"],
            ["loan_seq_num", "orig_upb", "curr_upb", "orig_interest_rate", "ltv", "cltv", "fico_orig", "prepayment_penalty_flag", "zero_bal_code"],
            ["account_id", "casa_balance", "term_deposit_balance", "net_interest_margin_bps", "rate_sensitivity_beta", "outflow_30d_pct", "deposit_churn_flag"],
            ["loan_id", "vin_hash", "vehicle_book_value", "ltv_pct", "days_past_due", "repo_date", "auction_proceeds", "charged_off"],
            ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud"],
            ["sme_customer_id", "overdraft_limit", "drawn_balance", "ebitda_interest_coverage", "days_overdrawn", "collateral_haircut_pct", "npl_default_flag"],
        ],
        IndustryType.ECOMMERCE: [
            ["order_id", "customer_unique_id", "order_status", "order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date", "payment_value", "review_score"],
            ["order_id", "user_id", "order_number", "order_dow", "order_hour_of_day", "days_since_prior_order", "product_id", "add_to_cart_order", "reordered"],
            ["t_dat", "customer_id", "article_id", "price", "sales_channel_id", "product_group_name", "age"],
            ["fullVisitorId", "visitNumber", "channelGrouping", "device_browser", "totals_pageviews", "totals_timeOnSite", "totals_transactionRevenue"],
            ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"],
            ["experiment_id", "user_id", "variant", "pre_exp_gmv_30d", "converted", "order_gmv", "refund_amount"],
            ["subscriber_id", "subscription_plan", "first_order_date", "mrr_usd", "cac_usd", "ltv_realized", "discount_code", "churned_subscriber"],
            ["asin", "seller_id", "glance_views", "buy_box_win_pct", "unit_session_percentage", "ordered_product_sales", "return_rate_pct"],
            ["campaign_id", "ad_group_id", "user_cookie_id", "ad_spend_usd", "impressions", "clicks", "add_to_cart_events", "attributed_gmv_7d", "roas"],
            ["sku_id", "category_name", "regular_price", "promo_price", "discount_depth_pct", "endcap_display_flag", "units_sold", "gross_margin_usd"],
            ["session_id", "customer_id", "pdp_views", "add_to_cart_count", "checkout_started", "payment_submitted", "order_completed", "cart_value_usd"],
            ["rma_id", "order_id", "customer_id", "item_category", "order_gmv", "refund_claimed_usd", "days_to_return", "historical_return_ratio", "wardrobing_fraud_flag"],
            ["loyalty_member_id", "tier_level", "recency_days", "purchase_frequency_12m", "monetary_spend_12m", "points_redeemed", "predicted_clv_12m"],
            ["customer_id", "first_touch_utm", "last_touch_utm", "marketing_touches", "cac_spend_usd", "first_order_gmv", "repeat_gmv_90d", "net_contribution_usd"],
            ["flash_sale_id", "user_id", "queue_wait_seconds", "cart_size", "sku_unit_price", "checkout_latency_ms", "payment_declined_flag", "purchased_gmv"],
        ],
        IndustryType.ACCOUNTING: [
            ["BUKRS", "BELNR", "GJAHR", "BLDAT", "BUDAT", "USNAM", "HKONT", "SHKZG", "DMBTR", "WRBTR", "WAERS"],
            ["JE_HEADER_ID", "JE_LINE_NUM", "LEDGER_ID", "PERIOD_NAME", "CODE_COMBINATION_ID", "ENTERED_DR", "ENTERED_CR", "CREATED_BY", "APPROVED_BY"],
            ["tranid", "trandate", "postingperiod", "subsidiary", "gl_account_no", "debit_amount", "credit_amount", "currency", "exchange_rate"],
            ["TxnID", "TxnType", "TxnDate", "RefNumber", "AccountRef", "DebitAmt", "CreditAmt", "RunningBalance"],
            ["voucher_id", "po_number", "grn_number", "invoice_number", "vendor_id", "invoice_date", "po_amount", "grn_amount", "invoice_amount"],
            ["customer_id", "invoice_id", "invoice_date", "due_date", "open_ar_balance", "aging_0_30", "aging_31_60", "aging_61_90", "aging_90_plus", "bad_debt_reserve"],
            ["expense_report_id", "employee_id", "approver_id", "merchant_name", "expense_date", "posting_date", "debit_expense_amt", "approval_threshold", "receipt_attached"],
            ["entity_code", "gl_account", "coa_category", "opening_balance", "period_debit", "period_credit", "ending_balance", "intercompany_flag"],
            ["recon_line_id", "gl_cash_account", "bank_stmt_date", "gl_posting_date", "bank_stmt_amount", "gl_book_amount", "deposit_in_transit", "outstanding_check", "reconciling_variance"],
            ["asset_id", "gl_asset_account", "acquisition_date", "historical_cost_debit", "accumulated_depreciation_credit", "useful_life_months", "monthly_depreciation_expense", "net_book_value"],
            ["company_cik", "fiscal_period", "dsri", "gmi", "aqi", "sgi", "depi", "sgai", "lvgi", "tata", "net_income", "operating_cash_flow", "beneish_m_score"],
            ["contract_id", "gl_revenue_account", "invoice_date", "posting_date", "billed_deferred_revenue_cr", "recognized_revenue_cr", "contract_asset_dr", "ssp_allocation"],
            ["payroll_voucher_id", "employee_no", "gl_payroll_account", "posting_date", "gross_pay_debit", "tax_withholding_credit", "net_pay_credit", "created_by", "approved_by"],
            ["ic_voucher_id", "sender_entity", "receiver_entity", "gl_ic_account", "transaction_currency", "fx_rate", "sender_debit_usd", "receiver_credit_usd", "markup_pct"],
            ["pcard_voucher_id", "gl_cost_center", "vendor_id", "effective_date", "posting_date", "debit_amount", "credit_amount", "created_by", "approved_by"],
        ],
        IndustryType.HEALTHCARE: [
            ["patient_id", "ICULOS", "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "Lactate", "WBC", "Creatinine", "SepsisLabel"],
            ["subject_id", "hadm_id", "admittime", "dischtime", "charlson_comorbidity_index", "lace_score", "los_days", "ed_visits_6m", "readmission_30d"],
            ["patientunitstayid", "subject_id", "apache_iv_score", "sofa_score", "gcs_score", "HR", "SBP", "DBP", "O2Sat", "hospital_expire_flag"],
            ["claim_id", "patient_id", "npi", "hcpcs_code", "cpt_code", "billed_amount", "allowed_amount", "paid_amount", "upcoding_flag"],
            ["claim_id", "patient_id", "attending_npi", "drg_code", "icd10_principal_dx", "los_days", "billed_amount", "allowed_amount", "paid_amount"],
            ["patient_id", "encounter_id", "treatment_arm", "ecog_status", "tumor_stage", "survival_months", "event_death_flag", "censored_flag", "Lactate", "WBC"],
            ["rx_claim_id", "patient_id", "prescriber_npi", "ndc_code", "days_supply", "daily_mme_dose", "billed_amount", "allowed_amount", "paid_amount"],
            ["encounter_id", "patient_id", "esi_triage_level", "door_to_doc_min", "HR", "SBP", "DBP", "Resp", "O2Sat", "Temp", "lwbs_outcome"],
            ["patient_id", "encounter_id", "egfr_value", "Creatinine", "uacr_mg_g", "hba1c_pct", "SBP", "DBP", "esrd_outcome"],
            ["case_id", "patient_id", "cpt_code", "icd10_code", "asa_class", "operative_duration_min", "HR", "SBP", "WBC", "Lactate", "ssi_30d_outcome"],
            ["encounter_id", "patient_id", "icd10_dx", "intake_phq9_score", "followup_phq9_score", "gad7_score", "los_days", "readmission_30d"],
            ["accession_id", "patient_id", "encounter_id", "cpt_code", "modality_ct_mri", "ai_critical_prob", "read_turnaround_min", "critical_outcome_flag"],
            ["patient_id", "icustay_id", "gestational_age_weeks", "birth_weight_g", "HR", "O2Sat", "Temp", "Resp", "WBC", "Lactate", "SepsisLabel"],
            ["episode_id", "patient_id", "hadm_id", "charlson_index", "lace_score", "adl_score", "fall_risk_score", "los_days", "readmission_30d"],
            ["specimen_id", "patient_id", "encounter_id", "Troponin", "Lactate", "Creatinine", "WBC", "potassium_mmol", "hemolysis_index", "critical_outcome"],
        ],
        IndustryType.TIMESERIES: [
            ["item_id", "dept_id", "cat_id", "store_id", "timestamp", "wm_yr_wk", "sales", "sell_price", "snap_CA"],
            ["Store", "Date", "DayOfWeek", "Sales", "Customers", "Open", "Promo", "StateHoliday", "SchoolHoliday"],
            ["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion", "dcoilwtico", "is_holiday"],
            ["building_id", "meter_id", "timestamp", "meter_reading", "air_temperature", "dew_temperature", "wind_speed"],
            ["timestamp", "Asset_ID", "open", "high", "low", "close", "volume", "vwap", "target_return"],
            ["timestamp", "zone_id", "load_mw", "day_ahead_lmp", "real_time_lmp", "wind_gen_mw", "temp_f", "lag_24h_load"],
            ["series_id", "date", "views", "rolling_mean_7", "rolling_mean_28", "lag_1", "lag_7"],
            ["sensor_id", "timestamp", "vibration_rms", "kurtosis_val", "spindle_rpm", "temp_c", "rolling_zscore"],
            ["series_id", "timestamp", "demand_qty", "lag_1_demand", "rolling_4w_mean", "is_holiday"],
            ["date", "series_id", "ust_10y_yield", "ust_2y_yield", "term_spread", "cpi_yoy", "fed_funds_rate", "lag_1m_cpi"],
            ["route_series_id", "date", "pax_volume", "seasonal_index", "lag_12m_pax", "rolling_3m_pax", "jet_fuel_price"],
            ["queue_series_id", "timestamp", "calls_offered", "lag_96_calls", "rolling_4_calls", "aht_sec", "is_holiday"],
            ["host_sensor_id", "timestamp", "cpu_usage_pct", "mem_usage_pct", "disk_iops", "rolling_std_cpu", "lag_1_cpu"],
            ["contract_series_id", "date", "open_price", "high_price", "low_price", "close_price", "volume", "rainfall_mm"],
            ["inverter_sensor_id", "timestamp", "ac_power_kw", "ghi_irradiance", "module_temp_c", "lag_1_power", "rolling_6_power"],
        ],
        IndustryType.SUPPLY_CHAIN: [
            ["Id", "L0_S0_F0", "L0_S0_D1", "L3_S38_F3952", "L3_S38_D3953", "good_qty", "scrap_qty", "Response"],
            ["unit_number", "time_in_cycles", "op_setting_1", "op_setting_2", "op_setting_3", "s_2", "s_3", "s_4", "s_11", "rul"],
            ["sku_id", "warehouse_id", "demand_qty", "order_qty", "on_hand_inventory", "safety_stock", "rop", "lead_time_days"],
            ["po_number", "vendor_id", "sku_id", "po_date", "promised_date", "grn_date", "order_qty", "received_qty", "lead_time_days", "otif_flag"],
            ["lot_id", "wafer_id", "machine_id", "chamber_pressure", "metrology_cd_nm", "good_qty", "scrap_qty", "oee_pct"],
            ["shipment_id", "container_id", "vendor_id", "sku_id", "po_date", "grn_date", "lead_time_days", "excursion_temp_c", "otif_flag", "order_qty", "demand_qty"],
            ["workcenter_machine_id", "sku_id", "planned_prod_min", "downtime_min", "good_qty", "scrap_qty", "oee_pct", "on_hand_inventory"],
            ["shipment_id", "carrier_scac", "warehouse_id", "sku_id", "po_date", "promised_date", "actual_delivery_date", "lead_time_days", "freight_cost_usd", "otif_flag"],
            ["parent_sku_id", "component_sku_id", "warehouse_id", "bom_qty_per", "uom", "soh", "moq", "rop", "lead_time_days", "demand_qty", "order_qty"],
            ["manifest_id", "warehouse_id", "sku_id", "promised_date", "actual_delivery_date", "lead_time_days", "order_qty", "demand_qty", "otif_flag"],
            ["batch_id", "reactor_machine_id", "sku_id", "catalyst_kg", "reaction_temp_c", "good_qty", "scrap_qty", "on_hand_inventory"],
            ["wave_id", "warehouse_id", "sku_id", "soh", "rop", "safety_stock", "demand_qty", "order_qty", "lead_time_days", "short_pick_qty"],
            ["part_sku_id", "depot_warehouse_id", "unit_number", "time_in_cycles", "soh", "rop", "lead_time_days", "demand_qty", "order_qty", "rul"],
            ["bl_shipment_id", "vendor_id", "warehouse_id", "sku_id", "po_date", "promised_date", "grn_date", "lead_time_days", "demurrage_days", "order_qty", "demand_qty", "otif_flag"],
            ["sku_id", "warehouse_id", "soh", "safety_stock", "rop", "moq", "lead_time_days", "demand_qty", "order_qty", "otif_flag"],
        ],
        IndustryType.HR: [
            ["EmployeeNumber", "Attrition", "Department", "JobLevel", "MonthlyIncome", "OverTime", "PercentSalaryHike", "YearsAtCompany", "YearsInCurrentRole", "Gender"],
            ["employee_id", "manager_id", "department", "job_level", "gender", "ethnicity", "base_salary", "grade_midpoint", "compa_ratio", "performance_rating"],
            ["candidate_id", "requisition_id", "department", "job_level", "gender", "ethnicity", "stage_onsite_pass", "offer_extended", "hired", "salary_offered", "grade_midpoint"],
            ["employee_id", "manager_id", "department", "years_at_company", "years_in_current_role", "absence_spells", "absence_days", "overtime", "attrition"],
            ["employee_id", "manager_id", "department", "tenure_years", "years_in_role", "base_salary", "grade_midpoint", "quota_attainment_pct", "overtime", "attrition", "gender"],
            ["employee_id", "manager_id", "department", "job_level", "years_at_company", "years_in_current_role", "performance_rating", "potential_score", "promoted", "gender", "base_salary", "grade_midpoint"],
            ["employee_id", "manager_id", "department", "enps_score", "engagement_score", "overtime", "absence_spells", "absence_days", "years_at_company", "years_in_current_role", "attrition"],
            ["employee_id", "manager_id", "department", "job_level", "gender", "years_at_company", "years_in_current_role", "training_hours", "promoted", "base_salary", "grade_midpoint"],
            ["employee_id", "manager_id", "department", "job_level", "gender", "base_salary", "grade_midpoint", "unvested_equity_usd", "years_at_company", "years_in_current_role", "attrition"],
            ["employee_id", "manager_id", "department", "overtime", "absence_spells", "absence_days", "years_at_company", "years_in_current_role", "safety_incident_flag", "attrition"],
            ["employee_id", "manager_id", "department", "hire_date", "years_at_company", "years_in_current_role", "absence_spells", "absence_days", "overtime", "attrition", "gender"],
            ["employee_id", "manager_id", "department", "job_level", "gender", "base_salary", "grade_midpoint", "overtime", "years_at_company", "years_in_current_role", "attrition"],
            ["employee_id", "manager_id", "department", "job_level", "gender", "ethnicity", "base_salary", "grade_midpoint", "compa_ratio", "promoted", "merit_hike_pct"],
            ["employee_id", "manager_id", "department", "job_level", "gender", "base_salary", "grade_midpoint", "years_at_company", "years_in_current_role", "hired", "overtime"],
            ["employee_id", "manager_id", "department", "job_level", "gender", "base_salary", "grade_midpoint", "retention_bonus_usd", "years_at_company", "years_in_current_role", "attrition"],
        ],
    }

    total_checked = 0
    for expected_industry, col_lists in schema_matrix.items():
        for idx, cols in enumerate(col_lists, start=1):
            sample_row = {c: 100.0 if ("amt" in c.lower() or "price" in c.lower() or "salary" in c.lower()) else 1 for c in cols}
            prof = profile_tabular_data(f"ds_{idx}", [sample_row, sample_row])
            decision = router.route(prof)
            assert decision.primary_industry == expected_industry, (
                f"Failed on {expected_industry.value} #{idx} ({cols}): got {decision.primary_industry.value} "
                f"with scores={decision.scores}"
            )
            total_checked += 1

    assert total_checked == 105


def test_sota_statistical_findings_engine() -> None:
    rows = [
        {"id": "K1", "x1": 10.0, "x2": 20.0, "skew_val": 1.0, "const_col": "SAME", "target": 0},
        {"id": "K2", "x1": 20.0, "x2": 40.0, "skew_val": 2.0, "const_col": "SAME", "target": 0},
        {"id": "K3", "x1": 30.0, "x2": 60.0, "skew_val": 3.0, "const_col": "SAME", "target": 0},
        {"id": "K4", "x1": 40.0, "x2": 80.0, "skew_val": 500.0, "const_col": "SAME", "target": 1},
    ]
    prof = profile_tabular_data("sota_stats_check", rows)
    findings = compute_sota_statistical_findings(prof, rows)
    assert len(findings) == 3
    finding_ids = {f.finding_id for f in findings}
    assert "sota_stat_collinearity_and_target_leakage" in finding_ids
    assert "sota_stat_distribution_skew_and_transforms" in finding_ids
    assert "sota_stat_entropy_and_cardinality_audit" in finding_ids


def test_dirty_data_and_degenerate_profiler_edge_cases() -> None:
    """Verify dirty formatted numeric strings, null markers, and empty/single-row datasets profile cleanly."""
    assert parse_dirty_numeric("$1,250.50") == 1250.50
    assert parse_dirty_numeric("(450.00)") == -450.00
    assert parse_dirty_numeric("($1,200.25)") == -1200.25
    assert parse_dirty_numeric("14.5%") == 14.5
    assert parse_dirty_numeric("N/A") is None
    assert parse_dirty_numeric("-") is None
    assert parse_dirty_numeric(float("nan")) is None

    dirty_rows = [
        {"amount_str": "$1,250.50", "rate_str": "14.5%", "all_null": "N/A"},
        {"amount_str": "(450.00)", "rate_str": "8.2%", "all_null": "-"},
        {"amount_str": "null", "rate_str": float("nan"), "all_null": ""},
    ]
    prof = profile_tabular_data("dirty_financials", dirty_rows)
    amt_col = prof.get_column("amount_str")
    rate_col = prof.get_column("rate_str")
    null_col = prof.get_column("all_null")

    assert amt_col is not None and amt_col.dtype == "numeric"
    assert amt_col.null_ratio == round(1 / 3, 4)
    assert rate_col is not None and rate_col.dtype == "numeric"
    assert "rate_or_ratio" in rate_col.semantic_tags
    assert null_col is not None and null_col.null_ratio == 1.0

    empty_prof = profile_tabular_data("empty_ds", [])
    assert empty_prof.row_count == 0 and empty_prof.column_count == 0
    single_empty = profile_tabular_data("single_empty_row", [{}])
    assert single_empty.row_count == 1 and single_empty.column_count == 0
    assert not math.isnan(single_empty.confidence)


def test_general_fallback_routing() -> None:
    rows = [
        {"color": "red", "weight_kg": 1.2, "height_cm": 34.0},
        {"color": "blue", "weight_kg": 2.5, "height_cm": 41.0},
    ]
    profile = profile_tabular_data("mystery_physical_objects", rows)
    router = DomainRouterClassifier()
    decision = router.route(profile)
    assert decision.primary_industry == IndustryType.GENERAL


def test_router_fastapi_endpoints() -> None:
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"

    ind_resp = client.get("/industries")
    assert ind_resp.status_code == 200
    industries = ind_resp.json()["industries"]
    for expected in ("banking", "accounting", "timeseries", "ecommerce", "healthcare", "supply_chain", "hr"):
        assert expected in industries

    route_resp = client.post(
        "/route",
        json={
            "dataset_name": "fraud_transactions",
            "rows": [
                {"transaction_id": "T1", "card_id": "C1", "fico": 640, "is_fraud": 1, "loan_amount": 500.0},
                {"transaction_id": "T2", "card_id": "C2", "fico": 780, "is_fraud": 0, "loan_amount": 120.0},
            ],
        },
    )
    assert route_resp.status_code == 200
    body = route_resp.json()
    assert body["primary_industry"] == "banking"
    assert body["confidence"] > 0.5
