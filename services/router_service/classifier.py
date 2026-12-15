"""Domain affinity classifier and router for multi-industry data analysis harnesses."""

from __future__ import annotations

import importlib
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.base_harness import BaseIndustryHarness
from libs.harness_core.models import DatasetProfile, IndustryType
from libs.harness_core.profiler import dotted_numeric_aliases

_BANKING_KEYWORDS: dict[str, float] = {
    "loan": 0.22,
    "loan_id": 0.25,
    "loan_amnt": 0.28,
    "loan_status": 0.26,
    "loan_seq_num": 0.28,
    "int_rate": 0.24,
    "fico_range_low": 0.28,
    "fico_orig": 0.28,
    "recoveries": 0.25,
    "checking_status": 0.28,
    "credit_history": 0.28,
    "credit_amount": 0.26,
    "savings_status": 0.26,
    "installment_rate": 0.25,
    "credit_risk": 0.28,
    "revolvingutilizationofunsecuredlines": 0.34,
    "numberoftime30_59dayspastduenotworse": 0.34,
    "numberoftimes90dayslate": 0.34,
    "seriousdlqin2yrs": 0.35,
    "debtratio": 0.28,
    "limit_bal": 0.30,
    "pay_0": 0.28,
    "pay_2": 0.26,
    "bill_amt1": 0.28,
    "bill_amt2": 0.26,
    "pay_amt1": 0.26,
    "default_payment_next_month": 0.34,
    "wire_id": 0.28,
    "remitter_bic": 0.32,
    "beneficiary_bic": 0.32,
    "jurisdiction_risk_score": 0.28,
    "wire_amount_usd": 0.28,
    "pep_flag": 0.30,
    "sar_filed": 0.32,
    "structuring_alert": 0.32,
    "obligor_id": 0.30,
    "internal_rating": 0.26,
    "pd_1yr": 0.32,
    "lgd_downturn": 0.32,
    "ead_drawn": 0.32,
    "undrawn_commitment": 0.28,
    "rwa": 0.32,
    "ifrs9_stage": 0.32,
    "orig_upb": 0.30,
    "curr_upb": 0.30,
    "orig_interest_rate": 0.26,
    "cltv": 0.28,
    "prepayment_penalty_flag": 0.28,
    "zero_bal_code": 0.28,
    "casa_balance": 0.32,
    "term_deposit_balance": 0.32,
    "net_interest_margin_bps": 0.32,
    "rate_sensitivity_beta": 0.28,
    "outflow_30d_pct": 0.26,
    "deposit_churn_flag": 0.30,
    "vin_hash": 0.24,
    "vehicle_book_value": 0.26,
    "ltv_pct": 0.28,
    "repo_date": 0.30,
    "auction_proceeds": 0.28,
    "charged_off": 0.28,
    "nameorig": 0.30,
    "oldbalanceorg": 0.32,
    "newbalanceorig": 0.32,
    "namedest": 0.30,
    "oldbalancedest": 0.32,
    "newbalancedest": 0.32,
    "sme_customer_id": 0.28,
    "overdraft_limit": 0.32,
    "drawn_balance": 0.28,
    "ebitda_interest_coverage": 0.28,
    "days_overdrawn": 0.32,
    "collateral_haircut_pct": 0.30,
    "npl_default_flag": 0.32,
    "credit": 0.18,
    "credit_score": 0.25,
    "fico": 0.28,
    "dpd": 0.28,
    "days_past_due": 0.28,
    "delinquency": 0.25,
    "default": 0.22,
    "is_default": 0.28,
    "default_flag": 0.28,
    "pd": 0.20,
    "lgd": 0.25,
    "ead": 0.25,
    "bureau": 0.22,
    "utilization": 0.20,
    "credit_limit": 0.22,
    "interest_rate": 0.20,
    "installment": 0.20,
    "principal": 0.18,
    "collateral": 0.22,
    "ltv": 0.22,
    "dti": 0.22,
    "is_fraud": 0.28,
    "isfraud": 0.30,
    "fraud": 0.24,
    "chargeback": 0.25,
    "card": 0.15,
    "card1": 0.25,
    "card2": 0.20,
    "addr1": 0.18,
    "dist1": 0.18,
    "productcd": 0.24,
    "transactiondt": 0.26,
    "transactionamt": 0.26,
    "transactionid": 0.20,
    "sk_id_curr": 0.32,
    "amt_credit": 0.30,
    "amt_annuity": 0.30,
    "amt_income_total": 0.28,
    "amt_goods_price": 0.24,
    "ext_source_1": 0.28,
    "ext_source_2": 0.28,
    "ext_source_3": 0.28,
    "days_birth": 0.24,
    "days_employed": 0.24,
    "p_2": 0.26,
    "d_39": 0.25,
    "b_1": 0.24,
    "s_3": 0.22,
    "aml": 0.25,
    "kyc": 0.25,
    "npl": 0.25,
    "nim": 0.22,
    "charge_off": 0.25,
    "recovery": 0.18,
}

_ACCOUNTING_KEYWORDS: dict[str, float] = {
    "debit": 0.28,
    "credit": 0.18,
    "debit_amount": 0.30,
    "credit_amount": 0.30,
    "debitamt": 0.30,
    "creditamt": 0.30,
    "entered_dr": 0.32,
    "entered_cr": 0.32,
    "period_debit": 0.30,
    "period_credit": 0.30,
    "debit_expense_amt": 0.30,
    "historical_cost_debit": 0.30,
    "accumulated_depreciation_credit": 0.32,
    "billed_deferred_revenue_cr": 0.32,
    "recognized_revenue_cr": 0.32,
    "contract_asset_dr": 0.32,
    "gross_pay_debit": 0.30,
    "tax_withholding_credit": 0.30,
    "net_pay_credit": 0.30,
    "sender_debit_usd": 0.30,
    "receiver_credit_usd": 0.30,
    "journal": 0.28,
    "journal_id": 0.30,
    "je_id": 0.30,
    "je_header_id": 0.32,
    "je_line_num": 0.28,
    "ledger_id": 0.30,
    "code_combination_id": 0.30,
    "tranid": 0.26,
    "trandate": 0.24,
    "postingperiod": 0.28,
    "subsidiary": 0.24,
    "gl_account_no": 0.32,
    "gl_account": 0.32,
    "gl_cash_account": 0.32,
    "gl_asset_account": 0.32,
    "gl_revenue_account": 0.32,
    "gl_payroll_account": 0.32,
    "gl_ic_account": 0.32,
    "gl_cost_center": 0.30,
    "gl_posting_date": 0.30,
    "gl_book_amount": 0.30,
    "gl_code": 0.30,
    "ledger": 0.25,
    "account_code": 0.26,
    "accountref": 0.28,
    "runningbalance": 0.26,
    "chart_of_accounts": 0.30,
    "coa": 0.24,
    "coa_category": 0.28,
    "voucher": 0.26,
    "voucher_id": 0.28,
    "payroll_voucher_id": 0.32,
    "ic_voucher_id": 0.32,
    "pcard_voucher_id": 0.32,
    "posting_date": 0.26,
    "effective_date": 0.18,
    "fiscal_period": 0.25,
    "fiscal_year": 0.22,
    "trial_balance": 0.32,
    "invoice": 0.22,
    "invoice_id": 0.25,
    "invoice_number": 0.25,
    "invoice_amount": 0.28,
    "po_amount": 0.26,
    "grn_amount": 0.26,
    "open_ar_balance": 0.32,
    "aging_0_30": 0.30,
    "aging_31_60": 0.30,
    "aging_61_90": 0.30,
    "aging_90_plus": 0.30,
    "bad_debt_reserve": 0.30,
    "expense_report_id": 0.30,
    "approval_threshold": 0.26,
    "receipt_attached": 0.26,
    "intercompany_flag": 0.28,
    "recon_line_id": 0.30,
    "deposit_in_transit": 0.30,
    "outstanding_check": 0.30,
    "reconciling_variance": 0.30,
    "monthly_depreciation_expense": 0.32,
    "net_book_value": 0.30,
    "company_cik": 0.28,
    "dsri": 0.30,
    "gmi": 0.28,
    "aqi": 0.28,
    "sgi": 0.28,
    "depi": 0.28,
    "sgai": 0.28,
    "lvgi": 0.28,
    "tata": 0.30,
    "beneish_m_score": 0.35,
    "operating_cash_flow": 0.28,
    "net_income": 0.26,
    "ssp_allocation": 0.30,
    "vendor": 0.20,
    "vendor_id": 0.22,
    "receivable": 0.25,
    "payable": 0.25,
    "ar_aging": 0.28,
    "ap_aging": 0.28,
    "cost_center": 0.25,
    "reconciliation": 0.25,
    "accrual": 0.25,
    "ebitda": 0.25,
    "approved_by": 0.20,
    "created_by": 0.16,
    "bukrs": 0.32,
    "belnr": 0.32,
    "hkont": 0.32,
    "dmbtr": 0.32,
    "wrbtr": 0.30,
    "shkzg": 0.32,
    "bldat": 0.28,
    "budat": 0.28,
    "usnam": 0.26,
    "gjahr": 0.28,
    "waers": 0.26,
    "sox": 0.30,
    "icfr": 0.30,
    "mus": 0.28,
    "sampling_interval": 0.30,
    "journal_entry_id": 0.32,
}

_TIMESERIES_KEYWORDS: dict[str, float] = {
    "timestamp": 0.18,
    "datetime": 0.16,
    "date": 0.10,
    "ds": 0.30,
    "y": 0.20,
    "series_id": 0.32,
    "route_series_id": 0.32,
    "queue_series_id": 0.32,
    "contract_series_id": 0.32,
    "sensor": 0.25,
    "sensor_id": 0.28,
    "host_sensor_id": 0.30,
    "inverter_sensor_id": 0.30,
    "telemetry": 0.26,
    "forecast": 0.30,
    "horizon": 0.28,
    "lag": 0.26,
    "rolling": 0.26,
    "seasonality": 0.28,
    "seasonal_index": 0.28,
    "trend": 0.22,
    "store_id": 0.22,
    "store": 0.20,
    "store_nbr": 0.28,
    "item_id": 0.22,
    "item_nbr": 0.28,
    "unit_sales": 0.26,
    "onpromotion": 0.26,
    "dcoilwtico": 0.32,
    "building_id": 0.26,
    "meter_id": 0.28,
    "meter_reading": 0.32,
    "air_temperature": 0.26,
    "dew_temperature": 0.26,
    "asset_id": 0.26,
    "target_return": 0.28,
    "load_mw": 0.30,
    "day_ahead_lmp": 0.32,
    "real_time_lmp": 0.32,
    "wind_gen_mw": 0.28,
    "lag_24h_load": 0.32,
    "rolling_mean_7": 0.30,
    "rolling_mean_28": 0.30,
    "lag_1": 0.28,
    "lag_7": 0.28,
    "vibration_rms": 0.30,
    "spindle_rpm": 0.26,
    "rolling_zscore": 0.30,
    "lag_1_demand": 0.32,
    "rolling_4w_mean": 0.32,
    "ust_10y_yield": 0.32,
    "ust_2y_yield": 0.32,
    "term_spread": 0.28,
    "cpi_yoy": 0.30,
    "fed_funds_rate": 0.30,
    "lag_1m_cpi": 0.32,
    "pax_volume": 0.28,
    "lag_12m_pax": 0.32,
    "rolling_3m_pax": 0.32,
    "calls_offered": 0.28,
    "lag_96_calls": 0.32,
    "rolling_4_calls": 0.32,
    "cpu_usage_pct": 0.28,
    "mem_usage_pct": 0.28,
    "rolling_std_cpu": 0.32,
    "lag_1_cpu": 0.32,
    "high_price": 0.26,
    "low_price": 0.26,
    "rainfall_mm": 0.24,
    "ac_power_kw": 0.30,
    "ghi_irradiance": 0.32,
    "lag_1_power": 0.32,
    "rolling_6_power": 0.32,
    "demand": 0.22,
    "sales_qty": 0.22,
    "units_sold": 0.18,
    "is_holiday": 0.24,
    "stateholiday": 0.28,
    "schoolholiday": 0.28,
    "dayofweek": 0.22,
    "holiday": 0.20,
    "promo": 0.20,
    "promotion": 0.20,
    "open_price": 0.26,
    "close_price": 0.26,
    "adj_close": 0.30,
    "vwap": 0.30,
    "wm_yr_wk": 0.32,
    "snap_ca": 0.30,
    "snap_tx": 0.30,
    "snap_wi": 0.30,
    "sell_price": 0.24,
    "volume": 0.18,
    "frequency": 0.20,
    "m5": 0.30,
    "rossmann": 0.30,
    "favorita": 0.28,
    "pjm": 0.26,
    "airline_passengers": 0.32,
    "sunspots": 0.30,
    "pm25": 0.28,
    "pm2_5": 0.28,
    "wikipedia": 0.24,
    "exchange_rate": 0.28,
}

_ECOMMERCE_KEYWORDS: dict[str, float] = {
    "order_id": 0.26,
    "cart_id": 0.28,
    "session_id": 0.25,
    "basket": 0.26,
    "product_id": 0.24,
    "article_id": 0.28,
    "t_dat": 0.26,
    "sales_channel_id": 0.26,
    "product_group_name": 0.26,
    "fullvisitorid": 0.32,
    "visitnumber": 0.28,
    "channelgrouping": 0.28,
    "device_browser": 0.26,
    "totals_pageviews": 0.30,
    "totals_timeonsite": 0.30,
    "totals_transactionrevenue": 0.32,
    "invoiceno": 0.24,
    "stockcode": 0.32,
    "unitprice": 0.28,
    "customerid": 0.24,
    "experiment_id": 0.28,
    "pre_exp_gmv_30d": 0.32,
    "order_gmv": 0.32,
    "subscriber_id": 0.28,
    "subscription_plan": 0.28,
    "first_order_date": 0.28,
    "mrr_usd": 0.28,
    "cac_usd": 0.30,
    "ltv_realized": 0.30,
    "churned_subscriber": 0.30,
    "asin": 0.34,
    "seller_id": 0.28,
    "glance_views": 0.30,
    "buy_box_win_pct": 0.34,
    "unit_session_percentage": 0.32,
    "ordered_product_sales": 0.32,
    "return_rate_pct": 0.28,
    "campaign_id": 0.26,
    "ad_group_id": 0.28,
    "user_cookie_id": 0.28,
    "ad_spend_usd": 0.28,
    "impressions": 0.24,
    "clicks": 0.24,
    "add_to_cart_events": 0.32,
    "attributed_gmv_7d": 0.32,
    "roas": 0.32,
    "regular_price": 0.30,
    "promo_price": 0.30,
    "discount_depth_pct": 0.30,
    "endcap_display_flag": 0.30,
    "gross_margin_usd": 0.26,
    "pdp_views": 0.32,
    "add_to_cart_count": 0.32,
    "checkout_started": 0.32,
    "payment_submitted": 0.28,
    "order_completed": 0.28,
    "cart_value_usd": 0.32,
    "rma_id": 0.30,
    "refund_claimed_usd": 0.30,
    "days_to_return": 0.30,
    "historical_return_ratio": 0.30,
    "wardrobing_fraud_flag": 0.34,
    "loyalty_member_id": 0.30,
    "recency_days": 0.30,
    "purchase_frequency_12m": 0.32,
    "monetary_spend_12m": 0.32,
    "points_redeemed": 0.28,
    "predicted_clv_12m": 0.34,
    "first_touch_utm": 0.32,
    "last_touch_utm": 0.32,
    "marketing_touches": 0.28,
    "cac_spend_usd": 0.30,
    "first_order_gmv": 0.32,
    "repeat_gmv_90d": 0.32,
    "flash_sale_id": 0.32,
    "queue_wait_seconds": 0.26,
    "cart_size": 0.30,
    "sku_unit_price": 0.28,
    "checkout_latency_ms": 0.30,
    "purchased_gmv": 0.32,
    "gmv": 0.28,
    "aov": 0.28,
    "clv": 0.28,
    "ltv_customer": 0.26,
    "rfm": 0.28,
    "recency": 0.24,
    "cart_abandonment": 0.28,
    "conversion": 0.24,
    "conversion_rate": 0.26,
    "checkout": 0.26,
    "refund_amount": 0.26,
    "return_flag": 0.26,
    "is_returned": 0.26,
    "discount_code": 0.24,
    "coupon_code": 0.24,
    "utm_source": 0.26,
    "channel_attribution": 0.26,
    "experiment_variant": 0.26,
    "ab_variant": 0.26,
    "unit_price": 0.20,
    "quantity": 0.18,
    "order_purchase_timestamp": 0.32,
    "order_delivered_customer_date": 0.32,
    "order_estimated_delivery_date": 0.32,
    "review_score": 0.28,
    "payment_value": 0.26,
    "reordered": 0.30,
    "add_to_cart_order": 0.32,
    "days_since_prior_order": 0.30,
    "churn": 0.26,
    "cohort": 0.26,
    "nps": 0.28,
    "user_agent": 0.28,
}

_HEALTHCARE_KEYWORDS: dict[str, float] = {
    "patient_id": 0.30,
    "subject_id": 0.30,
    "encounter_id": 0.30,
    "admission_id": 0.28,
    "hadm_id": 0.32,
    "icustay_id": 0.32,
    "patientunitstayid": 0.34,
    "iculos": 0.32,
    "admittime": 0.30,
    "dischtime": 0.30,
    "charttime": 0.28,
    "mrn": 0.30,
    "icd10": 0.30,
    "icd10_code": 0.30,
    "icd10_dx": 0.30,
    "icd10_principal_dx": 0.32,
    "icd_code": 0.30,
    "diagnosis_code": 0.28,
    "cpt_code": 0.30,
    "hcpcs_code": 0.30,
    "drg_code": 0.30,
    "ndc_code": 0.30,
    "loinc": 0.28,
    "heart_rate": 0.26,
    "hr": 0.22,
    "o2sat": 0.28,
    "sbp": 0.26,
    "dbp": 0.26,
    "map": 0.20,
    "resp": 0.22,
    "lactate": 0.28,
    "creatinine": 0.26,
    "wbc": 0.26,
    "troponin": 0.30,
    "potassium_mmol": 0.28,
    "hemolysis_index": 0.30,
    "systolic_bp": 0.26,
    "diastolic_bp": 0.26,
    "spo2": 0.28,
    "respiratory_rate": 0.26,
    "sofa_score": 0.30,
    "apache_iv_score": 0.32,
    "gcs_score": 0.30,
    "lace_score": 0.30,
    "charlson_comorbidity_index": 0.32,
    "charlson_index": 0.32,
    "los_days": 0.28,
    "ed_visits_6m": 0.30,
    "sepsislabel": 0.32,
    "hospital_expire_flag": 0.32,
    "dod": 0.24,
    "readmission": 0.28,
    "readmission_30d": 0.30,
    "readmitted_30d": 0.30,
    "in_hospital_mortality": 0.30,
    "length_of_stay": 0.26,
    "discharge_disposition": 0.28,
    "claim_id": 0.24,
    "rx_claim_id": 0.32,
    "npi": 0.28,
    "attending_npi": 0.32,
    "prescriber_npi": 0.32,
    "daily_mme_dose": 0.32,
    "days_supply": 0.28,
    "billed_amount": 0.24,
    "allowed_amount": 0.24,
    "paid_amount": 0.22,
    "upcoding_flag": 0.32,
    "treatment_arm": 0.28,
    "ecog_status": 0.32,
    "tumor_stage": 0.32,
    "survival_months": 0.28,
    "esi_triage_level": 0.32,
    "door_to_doc_min": 0.30,
    "lwbs_outcome": 0.30,
    "egfr_value": 0.32,
    "uacr_mg_g": 0.32,
    "hba1c_pct": 0.32,
    "esrd_outcome": 0.32,
    "asa_class": 0.32,
    "operative_duration_min": 0.30,
    "ssi_30d_outcome": 0.32,
    "intake_phq9_score": 0.32,
    "followup_phq9_score": 0.32,
    "gad7_score": 0.32,
    "accession_id": 0.28,
    "modality_ct_mri": 0.32,
    "gestational_age_weeks": 0.32,
    "birth_weight_g": 0.30,
    "adl_score": 0.28,
    "fall_risk_score": 0.28,
    "specimen_id": 0.28,
}

_SUPPLY_CHAIN_KEYWORDS: dict[str, float] = {
    "sku_id": 0.25,
    "parent_sku_id": 0.30,
    "component_sku_id": 0.30,
    "part_sku_id": 0.30,
    "warehouse_id": 0.28,
    "depot_warehouse_id": 0.30,
    "plant_id": 0.26,
    "supplier_id": 0.26,
    "shipment_id": 0.28,
    "bl_shipment_id": 0.32,
    "container_id": 0.26,
    "carrier_scac": 0.32,
    "manifest_id": 0.28,
    "wave_id": 0.28,
    "short_pick_qty": 0.30,
    "demurrage_days": 0.32,
    "excursion_temp_c": 0.28,
    "lot_id": 0.26,
    "wafer_id": 0.32,
    "chamber_pressure": 0.28,
    "metrology_cd_nm": 0.32,
    "batch_id": 0.26,
    "reactor_machine_id": 0.30,
    "workcenter_machine_id": 0.30,
    "planned_prod_min": 0.28,
    "downtime_min": 0.28,
    "bom_qty_per": 0.32,
    "po_number": 0.25,
    "po_date": 0.26,
    "grn_date": 0.28,
    "promised_date": 0.24,
    "actual_delivery_date": 0.24,
    "on_hand_inventory": 0.30,
    "on_hand_qty": 0.28,
    "soh": 0.28,
    "moq": 0.28,
    "rop": 0.28,
    "safety_stock": 0.30,
    "reorder_point": 0.30,
    "lead_time": 0.28,
    "lead_time_days": 0.30,
    "otif": 0.30,
    "otif_flag": 0.30,
    "stockout": 0.28,
    "stockout_flag": 0.30,
    "backorder": 0.26,
    "oee": 0.30,
    "oee_pct": 0.32,
    "scrap_rate": 0.28,
    "scrap_qty": 0.28,
    "good_qty": 0.26,
    "defect_rate": 0.26,
    "rul": 0.32,
    "remaining_useful_life": 0.32,
    "unit_number": 0.28,
    "time_in_cycles": 0.32,
    "op_setting_1": 0.30,
    "op_setting_2": 0.28,
    "op_setting_3": 0.28,
    "l0_s0_f0": 0.32,
    "l0_s0_d1": 0.32,
    "l3_s38_f3952": 0.32,
    "l3_s38_d3953": 0.32,
    "cycle_time": 0.24,
    "machine_id": 0.26,
    "bom_level": 0.28,
    "uom": 0.24,
    "order_qty": 0.24,
    "received_qty": 0.26,
    "demand_qty": 0.20,
    "bearing": 0.28,
    "vibration": 0.26,
    "rpm": 0.26,
    "dwell": 0.26,
    "reefer": 0.30,
    "demurrage": 0.28,
}

_HR_KEYWORDS: dict[str, float] = {
    "employee_id": 0.30,
    "emp_id": 0.28,
    "employeenumber": 0.32,
    "candidate_id": 0.30,
    "requisition_id": 0.28,
    "stage_onsite_pass": 0.30,
    "offer_extended": 0.30,
    "hired": 0.28,
    "salary_offered": 0.28,
    "grade_midpoint": 0.32,
    "quota_attainment_pct": 0.28,
    "potential_score": 0.28,
    "promoted": 0.28,
    "enps_score": 0.30,
    "training_hours": 0.28,
    "unvested_equity_usd": 0.30,
    "safety_incident_flag": 0.26,
    "merit_hike_pct": 0.30,
    "retention_bonus_usd": 0.30,
    "attrition": 0.30,
    "is_attrited": 0.30,
    "turnover": 0.26,
    "tenure": 0.25,
    "tenure_months": 0.28,
    "tenure_years": 0.28,
    "years_in_role": 0.28,
    "years_at_company": 0.28,
    "yearsatcompany": 0.30,
    "years_in_current_role": 0.28,
    "yearsincurrentrole": 0.30,
    "yearssincelastpromotion": 0.30,
    "yearswithcurrmanager": 0.30,
    "compa_ratio": 0.32,
    "base_salary": 0.26,
    "monthlyincome": 0.26,
    "percentsalaryhike": 0.30,
    "overtime": 0.26,
    "salary_band": 0.28,
    "pay_grade": 0.28,
    "job_level": 0.26,
    "joblevel": 0.28,
    "job_family": 0.26,
    "department": 0.20,
    "manager_id": 0.26,
    "performance_rating": 0.28,
    "engagement_score": 0.28,
    "enps": 0.28,
    "bradford_factor": 0.32,
    "absence_spells": 0.30,
    "absence_days": 0.28,
    "absenteeism": 0.28,
    "overtime_hours": 0.26,
    "hire_date": 0.26,
    "termination_date": 0.28,
    "exit_interview": 0.28,
    "time_to_fill": 0.28,
    "gig": 0.22,
    "contractor": 0.26,
    "hourly_rate": 0.28,
    "layoff": 0.28,
    "worker_id": 0.26,
}

_DEDICATED_TS_MARKERS = {
    "forecast",
    "horizon",
    "seasonality",
    "seasonal_index",
    "lag",
    "rolling",
    "series_id",
    "route_series_id",
    "queue_series_id",
    "contract_series_id",
    "host_sensor_id",
    "inverter_sensor_id",
    "sensor_id",
    "wm_yr_wk",
    "snap_ca",
    "snap_tx",
    "snap_wi",
    "ds",
    "vwap",
    "adj_close",
    "open_price",
    "close_price",
    "stateholiday",
    "schoolholiday",
    "dcoilwtico",
    "meter_reading",
    "day_ahead_lmp",
    "real_time_lmp",
    "load_mw",
    "vibration_rms",
    "ust_10y_yield",
    "cpi_yoy",
    "pax_volume",
    "calls_offered",
    "cpu_usage_pct",
    "ac_power_kw",
    "ghi_irradiance",
}

ALL_SPECIALIZED_INDUSTRIES: tuple[IndustryType, ...] = (
    IndustryType.BANKING,
    IndustryType.ACCOUNTING,
    IndustryType.TIMESERIES,
    IndustryType.ECOMMERCE,
    IndustryType.HEALTHCARE,
    IndustryType.SUPPLY_CHAIN,
    IndustryType.HR,
)


class RoutingDecision(BaseModel):
    """Result of evaluating a DatasetProfile across industry harnesses."""

    model_config = ConfigDict(extra="allow")

    dataset_name: str
    primary_industry: IndustryType
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    secondary_industries: list[IndustryType] = Field(default_factory=list)
    is_multi_perspective: bool = False
    scores: dict[str, float] = Field(default_factory=dict)
    matched_signals: dict[str, list[str]] = Field(default_factory=dict)
    rationale: str
    profile: DatasetProfile


_SHORT_TOKEN_RE_CACHE: dict[str, "re.Pattern[str]"] = {}


def _col_contains_token(col_lower: str, token: str) -> bool:
    """Check that `token` appears in a lowercased column name.

    Short tokens (<= 4 chars, e.g. 'oee', 'ead', 'rop', 'hr', 'p_2') are left-anchored to a
    word boundary (start of name or after '_') so acronyms cannot match mid-word: this
    prevents false positives like 'oee' inside 'emploee_id', 'ead' inside 'head_count',
    or 'rop' inside 'europe_region'. Longer tokens keep substring semantics so realistic
    names such as 'loan_amnt', 'ead_drawn', 'card1', or 'oee_pct' still match.
    """
    if len(token) <= 4:
        pat = _SHORT_TOKEN_RE_CACHE.get(token)
        if pat is None:
            pat = re.compile(rf"(?:^|_){re.escape(token)}")
            _SHORT_TOKEN_RE_CACHE[token] = pat
        return pat.search(col_lower) is not None
    return token in col_lower


def _normalize_tokens(name: str) -> set[str]:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower().strip("_")
    parts = [p for p in re.split(r"[^a-z0-9]+", snake) if p]
    tokens = set(parts)
    # Light inflection stemming so 'churned'/'orders'/'returned' hit 'churn'/'order'/'return'.
    for part in parts:
        for suffix in ("ed", "ing", "s"):
            if part.endswith(suffix) and not part.endswith(("ss", "us", "is")) and len(part) - len(suffix) >= 4:
                tokens.add(part[: -len(suffix)])
    tokens.add(snake)
    tokens.add(name.lower().strip())
    for i in range(len(parts) - 1):
        tokens.add(f"{parts[i]}_{parts[i + 1]}")
    for i in range(len(parts) - 2):
        tokens.add(f"{parts[i]}_{parts[i + 1]}_{parts[i + 2]}")
    # P1-7 shared canonical rule (libs.harness_core.profiler): dotted/scored
    # numerics contribute their squashed canonical token (pm2.5/PM2_5 -> 'pm25')
    # so the router and the domain harnesses agree on the same token.
    tokens |= dotted_numeric_aliases(name)
    return tokens


def _is_amex_schema(col_names_lower: set[str]) -> bool:
    has_p = any(re.match(r"^p_\d+$", c) for c in col_names_lower)
    has_b = any(re.match(r"^b_\d+$", c) for c in col_names_lower)
    has_d = any(re.match(r"^d_\d+$", c) for c in col_names_lower)
    return (has_p and has_b) or (has_p and has_d) or (has_b and has_d)


# P2 (Round 5): shipment-logistics context markers. >= 2 distinct markers across
# >= 2 columns is strong supply-chain evidence (USAID SCMS was mis-routed to
# accounting 0.60 vs supply_chain 0.38 purely on 'vendor' family matches).
_LOGISTICS_CONTEXT_MARKERS: tuple[str, ...] = (
    "shipment",
    "freight",
    "carrier",
    "delivery",
    "scheduled_delivery",
    "shipment_mode",
)

# Fix wave 10 batch B (KC16 DrivenData Pump it Up, finding 1 — the routing
# family issue, third-measured): public-utilities/infrastructure vocabulary.
# KC16's water-point data routed to ecommerce/merchandising at conf 0.36
# purely on 'quantity'/'quantity_group' tokens ("how much water" is not
# order quantity) — the same substring-overreach family as KC1's Ames
# housing->accounting ('dpo' inside 'EnclosedPorch', conf 0.20) and KC14's
# 3/4 insurance comps missing their harness. The fix is an honest branch:
# water/utility/infrastructure words (the domain vocabulary) PLUS the
# measured KC16 column shape (construction_year/gps_height/population/
# latitude/longitude/source/scheme — the water-point infrastructure
# schema) together are public-utilities evidence no specialized harness
# exists for, so the route goes to the GENERAL fallback carrying a
# public-utilities sub_domain whose gate set is exactly the honest CORE
# screens that already fire correctly on this data (high-missingness,
# sentinel, zero-inflation — KC16's own real findings) — no invented
# domain gates.
_PUBLIC_UTILITIES_PRIMARY_TOKENS: tuple[str, ...] = (
    "pump",
    "water",
    "waterpoint",
    "meter",
    "grid",
    "utility",
    "utilities",
    "infrastructure",
)

#: The measured KC16 water-point column shape. Matched against WHOLE name
#: tokens (the shared ``_normalize_tokens`` tokenizer) so 'construction_year',
#: 'gps_height', 'source_type' and 'scheme_management' all count while
#: 'parameter' never reads as 'meter'.
_PUBLIC_UTILITIES_SHAPE_TOKENS: tuple[str, ...] = (
    "construction_year",
    "gps_height",
    "population",
    "latitude",
    "longitude",
    "source",
    "scheme",
    "basin",
)

#: How many distinct shape tokens (alongside >= 1 primary token) the branch
#: requires — the KC16 schema carries 8 of 8; a conjunction guard so an
#: ecommerce utm_source or a taxi lat/lon pair can never fire the branch
#: alone (they carry 0 and <= 2 shape tokens respectively).
_PUBLIC_UTILITIES_MIN_SHAPE_TOKENS = 3


def public_utilities_shape_evidence(
    profile: DatasetProfile,
) -> tuple[bool, list[str]]:
    """(fires, sorted matched tokens) for the public-utilities shape (fix
    wave 10 batch B, KC16).

    Fires when the schema carries >= 1 water/utility/infrastructure primary
    token AND >= :data:`_PUBLIC_UTILITIES_MIN_SHAPE_TOKENS` distinct tokens
    of the measured KC16 water-point shape (construction_year/gps_height/
    population/latitude/longitude/source/scheme/basin). Whole-token
    matching (the shared ``_normalize_tokens`` tokenizer) so 'parameter'
    never reads as 'meter' and suffixed names ('waterpoint_type',
    'construction_year', 'population_served') still match. Shared by the
    router's disambiguation branch and the orchestrator's GENERAL fallback
    sub-domain detection, so the two layers can never disagree about what
    counts as public-utilities shape evidence."""
    col_tokens: set[str] = set()
    for column in profile.columns:
        col_tokens |= _normalize_tokens(column.name)
    col_tokens |= _normalize_tokens(profile.dataset_name)
    primary_hits = set(_PUBLIC_UTILITIES_PRIMARY_TOKENS) & col_tokens
    shape_hits = set(_PUBLIC_UTILITIES_SHAPE_TOKENS) & col_tokens
    fires = len(primary_hits) >= 1 and len(shape_hits) >= _PUBLIC_UTILITIES_MIN_SHAPE_TOKENS
    return fires, sorted(primary_hits | shape_hits)


def _logistics_context_markers(col_names_lower: set[str]) -> tuple[list[str], set[str]]:
    """Return (sorted distinct logistics markers, columns carrying any marker).

    A marker matches a column when it appears as a word-boundary-anchored
    substring (single-word markers) or as a token (multi-word markers like
    'Shipment Mode' whose underscore form is 'shipment_mode').
    """
    marker_cols: dict[str, set[str]] = {}
    for marker in _LOGISTICS_CONTEXT_MARKERS:
        for col in col_names_lower:
            if _col_contains_token(col, marker) or (
                "_" in marker and marker in _normalize_tokens(col)
            ):
                marker_cols.setdefault(marker, set()).add(col)
    markers = sorted(m for m, cs in marker_cols.items() if cs)
    all_cols: set[str] = set()
    for cols_ in marker_cols.values():
        all_cols |= cols_
    return markers, all_cols


def _has_dedicated_timeseries_markers(profile: DatasetProfile) -> bool:
    col_names_lower = {c.name.lower() for c in profile.columns}
    if _is_amex_schema(col_names_lower):
        return False
    for col in profile.columns:
        low = col.name.lower()
        tokens = _normalize_tokens(col.name)
        if (tokens & _DEDICATED_TS_MARKERS) or low.startswith(("lag_", "rolling_")):
            return True
    ds_tokens = _normalize_tokens(profile.dataset_name)
    return bool(ds_tokens & {"forecast", "timeseries", "time_series", "m5", "rossmann", "ohlcv", "prophet"})


def _heuristic_score_and_signals(
    industry: IndustryType,
    profile: DatasetProfile,
) -> tuple[float, list[str]]:
    keyword_map = {
        IndustryType.BANKING: _BANKING_KEYWORDS,
        IndustryType.ACCOUNTING: _ACCOUNTING_KEYWORDS,
        IndustryType.TIMESERIES: _TIMESERIES_KEYWORDS,
        IndustryType.ECOMMERCE: _ECOMMERCE_KEYWORDS,
        IndustryType.HEALTHCARE: _HEALTHCARE_KEYWORDS,
        IndustryType.SUPPLY_CHAIN: _SUPPLY_CHAIN_KEYWORDS,
        IndustryType.HR: _HR_KEYWORDS,
    }.get(industry, {})

    raw_score = 0.0
    signals: list[str] = []

    ds_tokens = _normalize_tokens(profile.dataset_name)
    for kw, weight in keyword_map.items():
        if kw in ds_tokens:
            raw_score += weight * 0.4
            signals.append(f"dataset_name:{kw}")

    col_names_lower = {c.name.lower() for c in profile.columns}
    amex_schema = industry in {IndustryType.BANKING, IndustryType.TIMESERIES, IndustryType.SUPPLY_CHAIN} and (
        _is_amex_schema(col_names_lower)
    )

    for col in profile.columns:
        col_tokens = _normalize_tokens(col.name)
        low_col = col.name.lower()
        matched_in_col: list[tuple[str, float]] = []
        for kw, weight in keyword_map.items():
            if kw in col_tokens or kw == low_col:
                matched_in_col.append((kw, weight))
        if industry == IndustryType.TIMESERIES and (
            (re.match(r"^d_\d+$", low_col) and not amex_schema)
            or low_col.startswith(("lag_", "rolling_"))
        ):
            matched_in_col.append(("ts_lag_or_day_col", 0.25))
        elif industry == IndustryType.SUPPLY_CHAIN and (
            re.match(r"^l\d+_s\d+_[fd]\d+$", low_col)
            or (
                re.match(r"^s_\d+$", low_col)
                and not amex_schema
                and any(k in col_names_lower for k in ("unit_number", "time_in_cycles", "op_setting_1", "rul"))
            )
        ):
            matched_in_col.append(("sensor_station_col", 0.18))
        elif industry == IndustryType.BANKING and (
            re.match(r"^v\d+$", low_col) or (amex_schema and re.match(r"^[pdbsr]_\d+$", low_col))
        ):
            matched_in_col.append(("banking_coded_col", 0.18))

        if matched_in_col:
            best_kw, best_w = max(matched_in_col, key=lambda x: x[1])
            raw_score += best_w
            signals.append(f"{col.name}->{best_kw}")

    # Domain combination bonuses
    if industry == IndustryType.ACCOUNTING:
        has_debit = any(
            _col_contains_token(c, "debit")
            or c in ("dmbtr", "wrbtr", "entered_dr", "contract_asset_dr")
            for c in col_names_lower
        )
        has_credit = any(
            _col_contains_token(c, "credit")
            or c in ("shkzg", "entered_cr", "recognized_revenue_cr")
            for c in col_names_lower
        )
        has_gl_or_je = any(
            any(
                _col_contains_token(c, k)
                for k in (
                    "gl_",
                    "journal",
                    "je_",
                    "voucher",
                    "account_code",
                    "accountref",
                    "ledger",
                    "posting_date",
                    "postingperiod",
                    "belnr",
                    "hkont",
                    "bukrs",
                    "budat",
                    "beneish",
                    "dsri",
                    "open_ar_balance",
                    "recon_line_id",
                    "expense_report_id",
                )
            )
            for c in col_names_lower
        )
        if has_debit and has_credit:
            raw_score += 0.35
            signals.append("combo:double_entry_debit_credit")
        if has_gl_or_je:
            raw_score += 0.25
            signals.append("combo:general_ledger_structure")

    elif industry == IndustryType.BANKING:
        has_credit_or_loan = any(
            any(
                _col_contains_token(c, k)
                for k in (
                    "loan",
                    "fico",
                    "dpd",
                    "days_past_due",
                    "bureau",
                    "lgd",
                    "ead",
                    "delinquen",
                    "sk_id_curr",
                    "amt_credit",
                    "amt_annuity",
                    "p_2",
                    "d_39",
                    "revolvingutilization",
                    "seriousdlqin2yrs",
                    "limit_bal",
                    "pay_0",
                    "rwa",
                    "ifrs9",
                    "orig_upb",
                    "casa_balance",
                    "overdraft_limit",
                )
            )
            for c in col_names_lower
        )
        has_fraud = any(
            any(
                _col_contains_token(c, k)
                for k in (
                    "is_fraud",
                    "isfraud",
                    "chargeback",
                    "aml",
                    "card",
                    "transactiondt",
                    "transactionamt",
                    "productcd",
                    "remitter_bic",
                    "sar_filed",
                    "oldbalanceorg",
                )
            )
            for c in col_names_lower
        )
        pca_v_count = sum(1 for c in col_names_lower if re.match(r"^v\d+$", c))
        if pca_v_count >= 3 and ("amount" in col_names_lower or "class" in col_names_lower):
            raw_score += 0.45
            signals.append("combo:pca_cardholder_fraud")
        if has_credit_or_loan:
            raw_score += 0.25
            signals.append("combo:credit_risk_indicators")
        if has_fraud:
            raw_score += 0.25
            signals.append("combo:fraud_aml_indicators")

    elif industry == IndustryType.ECOMMERCE:
        has_order_or_cart = any(
            any(
                _col_contains_token(c, k)
                for k in (
                    "order_id",
                    "cart",
                    "checkout",
                    "session_id",
                    "basket",
                    "order_purchase_timestamp",
                    "add_to_cart",
                    "article_id",
                    "fullvisitorid",
                    "stockcode",
                    "experiment_id",
                    "subscriber_id",
                    "asin",
                    "campaign_id",
                    "regular_price",
                    "rma_id",
                    "loyalty_member_id",
                    "first_touch_utm",
                    "flash_sale_id",
                )
            )
            for c in col_names_lower
        )
        has_merch = any(
            any(
                _col_contains_token(c, k)
                for k in (
                    "product_id",
                    "gmv",
                    "aov",
                    "clv",
                    "refund",
                    "discount",
                    "ab_variant",
                    "utm",
                    "review_score",
                    "payment_value",
                    "reordered",
                    "t_dat",
                    "totals_transactionrevenue",
                    "unitprice",
                    "mrr_usd",
                    "buy_box_win_pct",
                    "roas",
                    "promo_price",
                    "pdp_views",
                    "wardrobing",
                )
            )
            for c in col_names_lower
        )
        if has_order_or_cart and has_merch:
            raw_score += 0.28
            signals.append("combo:ecommerce_order_merchandising")

    elif industry == IndustryType.HEALTHCARE:
        has_patient = any(
            any(
                _col_contains_token(c, k)
                for k in (
                    "patient",
                    "subject_id",
                    "encounter",
                    "hadm",
                    "icustay",
                    "patientunitstayid",
                    "mrn",
                    "npi",
                    "claim_id",
                    "rx_claim_id",
                    "case_id",
                    "accession_id",
                    "episode_id",
                    "specimen_id",
                )
            )
            for c in col_names_lower
        )
        has_clinical = any(
            any(
                _col_contains_token(c, k)
                for k in (
                    "icd",
                    "cpt",
                    "hcpcs",
                    "drg",
                    "ndc_code",
                    "heart_rate",
                    "hr",
                    "o2sat",
                    "spo2",
                    "sbp",
                    "dbp",
                    "sofa",
                    "apache",
                    "sepsislabel",
                    "hospital_expire_flag",
                    "readmission",
                    "readmitted",
                    "mortality",
                    "lactate",
                    "troponin",
                    "egfr",
                    "phq9",
                    "ecog",
                    "esi_triage",
                    "charlson",
                )
            )
            for c in col_names_lower
        )
        if has_patient and has_clinical:
            raw_score += 0.30
            signals.append("combo:clinical_patient_encounter")

    elif industry == IndustryType.SUPPLY_CHAIN:
        has_sc = any(
            any(
                _col_contains_token(c, k)
                for k in (
                    "on_hand",
                    "soh",
                    "moq",
                    "rop",
                    "safety_stock",
                    "reorder_point",
                    "lead_time",
                    "otif",
                    "stockout",
                    "oee",
                    "rul",
                    "time_in_cycles",
                    "scrap",
                    "warehouse",
                    "po_date",
                    "grn_date",
                    "l0_s0",
                    "wafer_id",
                    "carrier_scac",
                    "bom_qty_per",
                    "demurrage_days",
                    # Condition-monitoring / predictive-maintenance signals.
                    "bearing",
                    "vibration",
                    "rpm",
                    "dwell",
                    "reefer",
                    "demurrage",
                )
            )
            for c in col_names_lower
        )
        if has_sc:
            raw_score += 0.28
            signals.append("combo:supply_chain_operations")
        # P2 (Round 5): shipment-logistics context — >= 2 distinct markers
        # (shipment/freight/carrier/delivery/scheduled_delivery/shipment_mode)
        # coexisting across >= 2 columns.
        logistics_markers, logistics_marker_cols = _logistics_context_markers(col_names_lower)
        if len(logistics_markers) >= 2 and len(logistics_marker_cols) >= 2:
            raw_score += 0.30
            signals.append(
                f"combo:shipment_logistics_context({','.join(logistics_markers)})"
            )

    elif industry == IndustryType.HR:
        has_emp = any(
            any(
                _col_contains_token(c, k)
                for k in (
                    "employee_id",
                    "emp_id",
                    "employeenumber",
                    "candidate_id",
                    "attrition",
                    "compa_ratio",
                    "grade_midpoint",
                    "pay_grade",
                    "tenure",
                    "yearsatcompany",
                    "years_at_company",
                    "monthlyincome",
                    "bradford_factor",
                    "absence_spells",
                )
            )
            for c in col_names_lower
        )
        if has_emp:
            raw_score += 0.28
            signals.append("combo:hr_workforce_analytics")

    elif industry == IndustryType.TIMESERIES:
        temporal_cols = [c for c in profile.columns if "temporal" in c.semantic_tags or c.dtype == "datetime"]
        numeric_cols = [c for c in profile.columns if c.dtype == "numeric"]
        if _has_dedicated_timeseries_markers(profile) and (temporal_cols or numeric_cols):
            raw_score += 0.30
            signals.append("combo:dedicated_timeseries_forecasting")

    score = round(min(1.0, max(0.0, raw_score)), 4)
    return score, signals


class DomainRouterClassifier:
    """Classifies datasets into industry domains by querying registered harnesses and semantic heuristics."""

    def __init__(
        self,
        harnesses: list[BaseIndustryHarness] | None = None,
        min_confidence: float = 0.20,
        multi_perspective_threshold: float = 0.45,
        multi_perspective_gap: float = 0.22,
    ) -> None:
        self._custom_harnesses_provided = harnesses is not None
        self._harnesses: dict[IndustryType, BaseIndustryHarness] = {}
        self.min_confidence = min_confidence
        self.multi_perspective_threshold = multi_perspective_threshold
        self.multi_perspective_gap = multi_perspective_gap

        if harnesses:
            for h in harnesses:
                self.register_harness(h)

    def register_harness(self, harness: BaseIndustryHarness) -> None:
        """Register an industry harness instance with the router."""
        self._harnesses[harness.industry] = harness

    def _ensure_default_harnesses_loaded(self) -> None:
        """Lazily import all 7 default industry harnesses if available in the workspace."""
        if self._custom_harnesses_provided:
            return

        default_specs = [
            (IndustryType.BANKING, "services.banking_harness.harness", "BankingHarness"),
            (IndustryType.ACCOUNTING, "services.accounting_harness.harness", "AccountingHarness"),
            (IndustryType.TIMESERIES, "services.timeseries_harness.harness", "TimeSeriesHarness"),
            (IndustryType.ECOMMERCE, "services.ecommerce_harness.harness", "EcommerceHarness"),
            (IndustryType.HEALTHCARE, "services.healthcare_harness.harness", "HealthcareHarness"),
            (IndustryType.SUPPLY_CHAIN, "services.supply_chain_harness.harness", "SupplyChainHarness"),
            (IndustryType.HR, "services.hr_harness.harness", "HRHarness"),
        ]
        for ind, mod_path, cls_name in default_specs:
            if ind not in self._harnesses:
                # Fail loud: a swallowed import error (e.g. missing numpy) used to
                # silently swap the real harness for the GENERAL fallback.
                mod = importlib.import_module(mod_path)
                self._harnesses[ind] = getattr(mod, cls_name)()

    @property
    def registered_industries(self) -> list[IndustryType]:
        self._ensure_default_harnesses_loaded()
        industries = list(self._harnesses.keys())
        for ind in ALL_SPECIALIZED_INDUSTRIES:
            if ind not in industries:
                industries.append(ind)
        return industries

    def get_harness(self, industry: IndustryType) -> BaseIndustryHarness | None:
        self._ensure_default_harnesses_loaded()
        return self._harnesses.get(industry)

    def _apply_cross_domain_disambiguation(
        self,
        profile: DatasetProfile,
        scores: dict[str, float],
        signals_map: dict[str, list[str]],
    ) -> None:
        """Resolve cross-domain column overlaps across all 105 industry dataset archetypes."""
        cols = {c.name.lower() for c in profile.columns}

        def _boost_winner(winner: IndustryType, losers: tuple[IndustryType, ...], tag: str) -> None:
            w_key = winner.value
            if w_key not in scores:
                return
            scores[w_key] = max(scores[w_key], 0.96)
            signals_map.setdefault(w_key, []).append(f"disambiguated:{tag}")
            for loser in losers:
                l_key = loser.value
                if l_key in scores and scores[l_key] >= scores[w_key] - 0.08:
                    scores[l_key] = round(min(scores[l_key], scores[w_key] - 0.14), 4)

        # 1. UCI Online Retail II & Retail Promo Elasticity vs Accounting / Supply Chain / TimeSeries
        if "stockcode" in cols or ({"invoiceno", "unitprice", "quantity"} <= cols):
            _boost_winner(
                IndustryType.ECOMMERCE,
                (IndustryType.ACCOUNTING, IndustryType.SUPPLY_CHAIN, IndustryType.TIMESERIES),
                "uci_online_retail_rfm",
            )
        if any(k in cols for k in ("regular_price", "promo_price", "discount_depth_pct", "endcap_display_flag")):
            if not any(k in cols for k in ("warehouse_id", "soh", "on_hand_inventory", "lead_time_days", "otif_flag")):
                _boost_winner(
                    IndustryType.ECOMMERCE,
                    (IndustryType.SUPPLY_CHAIN, IndustryType.TIMESERIES, IndustryType.ACCOUNTING),
                    "retail_promo_elasticity",
                )

        # 2. AP Three-Way Match, Corporate T&E & Payroll Clearing GL vs Supply Chain / HR
        if ("voucher_id" in cols or "invoice_amount" in cols) and ("po_amount" in cols or "grn_amount" in cols):
            _boost_winner(
                IndustryType.ACCOUNTING,
                (IndustryType.SUPPLY_CHAIN, IndustryType.ECOMMERCE),
                "ap_three_way_match",
            )
        if any(
            k in cols
            for k in (
                "expense_report_id",
                "debit_expense_amt",
                "payroll_voucher_id",
                "gl_payroll_account",
                "gross_pay_debit",
                "pcard_voucher_id",
            )
        ):
            _boost_winner(
                IndustryType.ACCOUNTING,
                (IndustryType.HR, IndustryType.BANKING, IndustryType.ECOMMERCE),
                "gl_expense_payroll_audit",
            )

        # 3. Give Me Some Credit & European PCA Fraud vs HR / TimeSeries
        if any(
            k in cols
            for k in (
                "revolvingutilizationofunsecuredlines",
                "seriousdlqin2yrs",
                "numberoftimes90dayslate",
                "limit_bal",
                "default_payment_next_month",
            )
        ):
            _boost_winner(
                IndustryType.BANKING,
                (IndustryType.HR, IndustryType.ACCOUNTING, IndustryType.TIMESERIES),
                "consumer_credit_delinquency",
            )
        if sum(1 for c in cols if re.match(r"^v\d+$", c)) >= 3 and ("amount" in cols or "class" in cols):
            _boost_winner(
                IndustryType.BANKING,
                (IndustryType.TIMESERIES, IndustryType.GENERAL),
                "pca_cardholder_fraud",
            )
        if _is_amex_schema(cols):
            _boost_winner(
                IndustryType.BANKING,
                (IndustryType.TIMESERIES, IndustryType.SUPPLY_CHAIN, IndustryType.GENERAL),
                "amex_credit_default_schema",
            )

        # 4. Intermittent Spare Parts / Dedicated Time-Series with lag/rolling/series_id vs Supply Chain
        has_sc_ops = any(
            k in cols
            for k in (
                "warehouse_id",
                "depot_warehouse_id",
                "soh",
                "on_hand_inventory",
                "rop",
                "safety_stock",
                "lead_time_days",
                "order_qty",
                "otif_flag",
                "rul",
                "time_in_cycles",
                "good_qty",
                "scrap_qty",
            )
        )
        # Condition-monitoring columns (bearing/vibration/rpm/dwell/reefer/demurrage)
        # also count as supply-chain operations evidence — token-aware so suffixed
        # names like 'bearing_temp_c' or 'reefer_temp_c' are recognized.
        has_cm_ops = any(
            _col_contains_token(c, k)
            for k in ("bearing", "vibration", "rpm", "dwell", "reefer", "demurrage")
            for c in cols
        )
        if _has_dedicated_timeseries_markers(profile) and not (has_sc_ops or has_cm_ops):
            _boost_winner(
                IndustryType.TIMESERIES,
                (IndustryType.SUPPLY_CHAIN, IndustryType.ECOMMERCE, IndustryType.BANKING),
                "dedicated_timeseries_forecast",
            )

        # 6. P2 (Round 5): shipment-logistics context must beat BARE accounting
        # vendor-family matches (USAID SCMS mis-route: accounting 0.60 vs
        # supply_chain 0.38 on 'Vendor'/'Vendor ID' tokens). When >= 2 logistics
        # markers coexist and accounting's evidence carries NO double-entry /
        # GL structure (no debit/credit/journal/voucher/ledger tokens), the
        # vendor tokens are shipment-procurement fields, not bookkeeping: dampen
        # accounting below the boosted supply-chain score.
        logistics_markers, logistics_marker_cols = _logistics_context_markers(cols)
        if len(logistics_markers) >= 2 and len(logistics_marker_cols) >= 2:
            sc_key = IndustryType.SUPPLY_CHAIN.value
            acct_key = IndustryType.ACCOUNTING.value
            if sc_key in scores and scores.get(sc_key, 0.0) > 0:
                acct_structural = any(
                    _col_contains_token(c, "debit")
                    or _col_contains_token(c, "credit")
                    or _col_contains_token(c, "journal")
                    or _col_contains_token(c, "voucher")
                    or _col_contains_token(c, "ledger")
                    or _col_contains_token(c, "gl_")
                    or _col_contains_token(c, "je_")
                    or _col_contains_token(c, "posting_date")
                    or _col_contains_token(c, "postingperiod")
                    or c in ("dmbtr", "wrbtr", "shkzg", "belnr", "hkont", "bukrs", "budat")
                    for c in cols
                )
                acct_score = scores.get(acct_key, 0.0)
                if not acct_structural and acct_score >= 0.20 and acct_score > scores[sc_key]:
                    dampened = round(max(0.0, scores[sc_key] - 0.05), 4)
                    scores[acct_key] = dampened
                    signals_map.setdefault(acct_key, []).append(
                        "dampened:vendor_family_matches_under_shipment_context"
                    )
                    signals_map.setdefault(sc_key, []).append(
                        "disambiguated:shipment_logistics_beats_vendor_accounting"
                    )

        # 5. General Cross-Industry Timestamp Disambiguation:
        # When any of the 6 non-TS industries has strong domain signals and dedicated TS markers are absent
        if IndustryType.TIMESERIES.value in scores and not _has_dedicated_timeseries_markers(profile):
            non_ts_scores = [sc for k, sc in scores.items() if k != IndustryType.TIMESERIES.value]
            max_non_ts = max(non_ts_scores, default=0.0)
            if max_non_ts >= 0.45:
                ts_val = scores[IndustryType.TIMESERIES.value]
                if ts_val >= max_non_ts - 0.10:
                    scores[IndustryType.TIMESERIES.value] = round(max(0.0, min(ts_val * 0.55, max_non_ts - 0.15)), 4)
                    signals_map.setdefault(IndustryType.TIMESERIES.value, []).append(
                        "dampened:transactional_timestamp_disambiguation"
                    )

        # 7. Fix wave 10 batch B (KC16 finding 1 — the routing-family issue,
        # third-measured): public-utilities/infrastructure shape beats every
        # specialized industry's token overreach. KC16's water-point data
        # routed to ecommerce/merchandising at conf 0.36 purely on
        # 'quantity'/'quantity_group' tokens — the same substring-overreach
        # family as KC1's Ames housing->accounting ('dpo' inside
        # 'EnclosedPorch') and KC14's 3/4 insurance comps missing their
        # harness. When the schema carries the water/utility vocabulary AND
        # the measured KC16 column shape (>= 1 primary + >= 3 shape tokens),
        # no specialized harness exists for it: every specialized score is
        # capped below min_confidence so the route lands on the GENERAL
        # fallback carrying the public-utilities sub_domain (orchestrator),
        # whose gate set is exactly the honest CORE screens that already
        # fire correctly on this data (KC16: high-missingness, sentinel,
        # zero-inflation). Dedicated-timeseries datasets keep their route
        # (rule 4's marker evidence wins; the branch is not a
        # forecast-shape killer), and the scores stay visible in the
        # RoutingDecision — only the route is corrected.
        pu_fires, _pu_tokens = public_utilities_shape_evidence(profile)
        if pu_fires and not _has_dedicated_timeseries_markers(profile):
            pu_cap = round(max(0.0, self.min_confidence - 0.01), 4)
            for key in scores:
                if scores[key] > pu_cap:
                    scores[key] = pu_cap
                    signals_map.setdefault(key, []).append(
                        "suppressed:public_utilities_shape"
                    )

    def score_profile(self, profile: DatasetProfile) -> tuple[dict[str, float], dict[str, list[str]]]:
        """Compute affinity scores and matched signals across all industry domains with disambiguation."""
        self._ensure_default_harnesses_loaded()

        scores: dict[str, float] = {}
        signals_map: dict[str, list[str]] = {}

        target_industries = (
            list(self._harnesses.keys())
            if self._custom_harnesses_provided
            else list(ALL_SPECIALIZED_INDUSTRIES)
        )

        for ind in target_industries:
            heur_score, signals = _heuristic_score_and_signals(ind, profile)
            harness = self._harnesses.get(ind)
            if harness is not None:
                try:
                    h_score = float(harness.detect_affinity(profile))
                except Exception:
                    h_score = 0.0
                if self._custom_harnesses_provided and len(target_industries) < len(ALL_SPECIALIZED_INDUSTRIES):
                    final_score = round(min(1.0, max(0.0, h_score)), 4)
                else:
                    final_score = round(min(1.0, max(h_score, heur_score)), 4)
            else:
                final_score = heur_score

            scores[ind.value] = final_score
            signals_map[ind.value] = signals

        self._apply_cross_domain_disambiguation(profile, scores, signals_map)
        return scores, signals_map

    def route(self, profile: DatasetProfile) -> RoutingDecision:
        """Route a DatasetProfile to the highest-affinity industry harness with multi-perspective fallback."""
        scores, signals_map = self.score_profile(profile)

        if not scores:
            updated_profile = profile.model_copy(
                update={"detected_industry": IndustryType.GENERAL, "confidence": 0.0}
            )
            return RoutingDecision(
                dataset_name=profile.dataset_name,
                primary_industry=IndustryType.GENERAL,
                confidence=0.0,
                secondary_industries=[],
                is_multi_perspective=False,
                scores={},
                matched_signals={},
                rationale="No industry harnesses scored the dataset; defaulting to GENERAL.",
                profile=updated_profile,
            )

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_ind_str, top_score = ranked[0]

        if top_score < self.min_confidence:
            primary_industry = IndustryType.GENERAL
            confidence = round(top_score, 4)
            secondary: list[IndustryType] = []
            rationale = (
                f"Highest domain score ({top_ind_str}={top_score:.2f}) is below minimum confidence threshold "
                f"({self.min_confidence:.2f}); routing to GENERAL fallback harness."
            )
            # Fix wave 10 batch B (KC16): name the recognized shape honestly
            # when the public-utilities branch is why the specialized scores
            # were suppressed — the operator must see BOTH the cap and the
            # destination sub-domain.
            pu_fires, pu_tokens = public_utilities_shape_evidence(profile)
            if pu_fires:
                rationale += (
                    " Public-utilities/infrastructure shape recognized "
                    f"(vocabulary evidence: {pu_tokens}) — no specialized industry "
                    "harness exists for it, so the specialized scores are capped "
                    "below the confidence bar and the dataset routes to the "
                    "GENERAL fallback with the public-utilities sub-domain "
                    "(KC16: water-point data mis-routed to ecommerce/"
                    "merchandising at conf 0.36 on 'quantity' tokens alone; the "
                    "core missingness/sentinel/zero-inflation screens are the "
                    "honest gate set and already fire correctly on this shape)."
                )
        else:
            primary_industry = IndustryType(top_ind_str)
            confidence = round(top_score, 4)
            secondary = []
            for ind_str, sc in ranked[1:]:
                if sc >= self.multi_perspective_threshold and (top_score - sc) <= self.multi_perspective_gap:
                    secondary.append(IndustryType(ind_str))

            top_signals = ", ".join(signals_map.get(top_ind_str, [])[:6]) or "domain harness affinity"
            if secondary:
                sec_names = ", ".join(s.value for s in secondary)
                rationale = (
                    f"Routed to primary industry '{primary_industry.value}' (confidence={confidence:.2f} via "
                    f"[{top_signals}]) with secondary multi-perspective overlay: [{sec_names}]."
                )
            else:
                rationale = (
                    f"Routed to primary industry '{primary_industry.value}' (confidence={confidence:.2f} via "
                    f"[{top_signals}])."
                )

        updated_profile = profile.model_copy(
            update={
                "detected_industry": primary_industry,
                "confidence": confidence,
            }
        )

        return RoutingDecision(
            dataset_name=profile.dataset_name,
            primary_industry=primary_industry,
            confidence=confidence,
            secondary_industries=secondary,
            is_multi_perspective=bool(secondary),
            scores=scores,
            matched_signals=signals_map,
            rationale=rationale,
            profile=updated_profile,
        )


def score_all_industries(profile: DatasetProfile) -> dict[str, float]:
    """Convenience helper to score a DatasetProfile across all default industries."""
    classifier = DomainRouterClassifier()
    scores, _ = classifier.score_profile(profile)
    return scores
