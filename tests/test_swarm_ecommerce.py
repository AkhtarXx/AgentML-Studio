"""Swarm benchmark suite for the E-COMMERCE / RETAIL domain agent (`ecommerce-agent-r3`).

19 rich benchmark datasets (8-20 rows, 8-14 realistic columns each) modeled on famous
real-world sources (Kaggle Olist, UCI Online Retail II, Instacart Market Basket, Criteo,
IBM Telco Churn, Black Friday, Amazon Reviews, BG/NBD CLV, RFM, cart-abandonment
clickstream, cohort retention, RMA refund ledgers, Olist delivery NPS) plus Round-3
additions: a 3-arm multi-arm SRM contract dataset, a CUPED covariate A/B test, and a
GA4-style bot-velocity clickstream.

Every dataset asserts end-to-end orchestrator routing, harness affinity dominance,
exact sub-domain detection, payload invariants, AND behavioral flaw detection:
the harness MUST catch the injected data-science trap (post-checkout leakage, SRM
sample-ratio mismatch, bot/crawler user-agents, naive linear CLV, missing entity
grouping, missing session timestamps, mixed currencies, negative quantities,
duplicate order records, right-censored cohorts, zero-inflated conversion, PII,
impossible NPS / over-refund values) via `what_to_ignore`, failed quality gates,
or `real_data_findings` — not just route the dataset.

Round-3 capabilities under test (research gap items E1-E5):
- E2: SRM contract (arm_counts + expected_allocation metadata, exact chi-square
  p-values for any arm count via a pure-Python regularized incomplete gamma).
- E1: CUPED theta / variance-reduction computation (ECM-FIND-14).
- E3: pure-Python BG/NBD + Gamma-Gamma fit with P(alive), DERT, and a
  naive-vs-probabilistic CLV delta (ECM-FIND-15).
- E4: bot filtering 2.0 (events/min ratio via session_duration_sec, expanded
  IAB-style UA list, bot-share-by-arm asymmetry feeding the SRM diagnosis).
- E5: guardrail / peeking-mSPRT / attribution-incrementality guidance text.

Round-5 REAL-DATA fixes under test (from benchmark/real_data/ecommerce_validation.json):
- Sample-Superstore blindness: `Profit`/`Sales` join the monetary/value tokens, so
  negative-Profit return rows fail ECM-GATE-02 and erode the GMV bridge (ECM-FIND-02).
- Olist `unavailable` order status joins the invalid/cancelled set of ECM-GATE-04.
- ECM-FIND-04 repeat rate recomputed on unique order/customer keys with both
  line-item and unique-key counts reported (Superstore's bogus 99.37% line-item rate).
- Vacuous-finding guards: RFM/funnel findings must NOT emit when their measure
  columns are absent/degenerate (telco churn previously emitted AOV=0.0).
- Missing-delivery-date-vs-status finding (ECM-FIND-16) and mandatory-field
  missingness reported at ANY ratio below the CORE 20% threshold (ECM-FIND-17).

Round-7 SRM/experiment upgrades under test (P1.9 + P3, lane 10):
- Row-share SRM evidence labeled ADVISORY / LOW CONFIDENCE without arm_counts
  (rows are not randomization units); arm_counts metadata path preferred (F5).
- SRM root-cause taxonomy block: severity bucket + the 25 Fabijan causes across
  assignment/execution/log-processing/triggering + treatment-effect note + A/A (F1/F2).
- srm_p_threshold as a documented parameter (default 0.001; Statsig warns <0.01) (F5).
- Bot remediation: filter ONLY by pre-exposure signals, never in-experiment
  engagement (MSN carousel SRM flipped a ship decision); per-arm bot rates (F3).
- A/A, novelty/primacy + trigger-day (LinkedIn 4 biases), CUPED pre-exposure
  covariate, peeking 26.1% FPR example in workflow text (F6-F9).
- BG/NBD grain check (order vs line-item; line-level frequency understates
  dropout) + holdout sanity + archived-lifetimes caveat (F6/F14).
- Stockout zeros = CENSORED demand wording in playbooks (F8).
"""

from __future__ import annotations

import math
import re
from typing import Any

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.ecommerce_harness.harness import EcommerceHarness, _chi2_sf, _compute_srm_chi2
from services.ecommerce_harness.playbooks import (
    ECOMMERCE_ANALYSIS_ANGLES,
    ECOMMERCE_COMPETITION_INSIGHTS,
    ECOMMERCE_PLAYBOOKS,
    ECOMMERCE_QUALITY_GATES,
    SUB_DOMAINS as ECOMMERCE_SUB_DOMAINS,
)
from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest

RETENTION = "customer_retention_clv_and_rfm"
MERCHANDISING = "merchandising_basket_and_conversion_funnel"
EXPERIMENTATION = "experimentation_ab_testing_and_promotions"


def _entry(
    dataset_name: str,
    expected_sub_domain: str,
    rows: list[dict[str, Any]],
    flaw_injected: str,
    expected_detection: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "dataset_name": dataset_name,
        "expected_sub_domain": expected_sub_domain,
        "rows": rows,
        "metadata": metadata or {},
        "flaw_injected": flaw_injected,
        "expected_detection": expected_detection,
    }


# ---------------------------------------------------------------------------
# Dataset 1: Kaggle Olist Brazilian E-Commerce — post-checkout leakage
# (refund_flag / cancellation_status used as conversion features)
# ---------------------------------------------------------------------------
OLIST_BRAZILIAN_ECOMMERCE = _entry(
    "olist_brazilian_ecommerce",
    RETENTION,
    [
        {"order_id": "e28cc4a2a1", "customer_unique_id": "CU-1001", "order_status": "delivered", "order_purchase_timestamp": "2025-03-01 14:23:00", "order_delivered_customer_date": "2025-03-06 10:15:00", "order_estimated_delivery_date": "2025-03-09 00:00:00", "payment_value": 189.90, "freight_value": 18.35, "review_score": 5, "refund_flag": 0, "cancellation_status": None},
        {"order_id": "e28cc4a2a2", "customer_unique_id": "CU-1001", "order_status": "delivered", "order_purchase_timestamp": "2025-03-12 09:41:00", "order_delivered_customer_date": "2025-03-15 17:02:00", "order_estimated_delivery_date": "2025-03-18 00:00:00", "payment_value": 84.50, "freight_value": 12.90, "review_score": 5, "refund_flag": 0, "cancellation_status": None},
        {"order_id": "e28cc4a2a3", "customer_unique_id": "CU-1002", "order_status": "delivered", "order_purchase_timestamp": "2025-03-03 20:11:00", "order_delivered_customer_date": "2025-03-21 19:30:00", "order_estimated_delivery_date": "2025-03-10 00:00:00", "payment_value": 210.00, "freight_value": 22.10, "review_score": 1, "refund_flag": 0, "cancellation_status": None},
        {"order_id": "e28cc4a2a4", "customer_unique_id": "CU-1003", "order_status": "cancelled", "order_purchase_timestamp": "2025-03-04 11:05:00", "order_delivered_customer_date": None, "order_estimated_delivery_date": "2025-03-12 00:00:00", "payment_value": 149.00, "freight_value": 15.00, "review_score": 1, "refund_flag": 1, "cancellation_status": "customer_cancelled_pre_shipment"},
        {"order_id": "e28cc4a2a5", "customer_unique_id": "CU-1004", "order_status": "delivered", "order_purchase_timestamp": "2025-03-07 16:47:00", "order_delivered_customer_date": "2025-03-19 12:00:00", "order_estimated_delivery_date": "2025-03-14 00:00:00", "payment_value": 320.75, "freight_value": 28.40, "review_score": 2, "refund_flag": 0, "cancellation_status": None},
        {"order_id": "e28cc4a2a6", "customer_unique_id": "CU-1005", "order_status": "delivered", "order_purchase_timestamp": "2025-03-09 08:30:00", "order_delivered_customer_date": "2025-03-11 09:00:00", "order_estimated_delivery_date": "2025-03-13 00:00:00", "payment_value": 59.90, "freight_value": 8.75, "review_score": 4, "refund_flag": 0, "cancellation_status": None},
        {"order_id": "e28cc4a2a7", "customer_unique_id": "CU-1002", "order_status": "delivered", "order_purchase_timestamp": "2025-03-15 13:20:00", "order_delivered_customer_date": "2025-03-17 15:45:00", "order_estimated_delivery_date": "2025-03-20 00:00:00", "payment_value": 98.25, "freight_value": 11.20, "review_score": 5, "refund_flag": 0, "cancellation_status": None},
        {"order_id": "e28cc4a2a8", "customer_unique_id": "CU-1006", "order_status": "cancelled", "order_purchase_timestamp": "2025-03-16 22:10:00", "order_delivered_customer_date": None, "order_estimated_delivery_date": "2025-03-24 00:00:00", "payment_value": 76.40, "freight_value": 9.90, "review_score": 1, "refund_flag": 1, "cancellation_status": "payment_declined_cancelled"},
        {"order_id": "e28cc4a2a9", "customer_unique_id": "CU-1004", "order_status": "delivered", "order_purchase_timestamp": "2025-03-18 10:02:00", "order_delivered_customer_date": "2025-03-22 14:20:00", "order_estimated_delivery_date": "2025-03-25 00:00:00", "payment_value": 132.60, "freight_value": 13.15, "review_score": 4, "refund_flag": 0, "cancellation_status": None},
    ],
    "post-checkout leakage: refund_flag + cancellation_status kept as conversion features",
    "ECM-GATE-01 blocker fails listing refund_flag/cancellation_status; both in what_to_ignore",
)

# ---------------------------------------------------------------------------
# Dataset 2: UCI Online Retail II — negative quantities (C-cancellation invoices
# mixed into demand)
# ---------------------------------------------------------------------------
ONLINE_RETAIL_II_UCI = _entry(
    "online_retail_ii_uci",
    RETENTION,
    [
        {"InvoiceNo": "537264", "StockCode": "85123A", "Description": "WHITE HANGING HEART T-LIGHT HOLDER", "Quantity": 6, "InvoiceDate": "2025-01-10 08:26:00", "UnitPrice": 2.55, "CustomerID": "17850", "Country": "United Kingdom"},
        {"InvoiceNo": "537265", "StockCode": "22633", "Description": "HAND WARMER UNION JACK", "Quantity": 6, "InvoiceDate": "2025-01-11 08:28:00", "UnitPrice": 1.85, "CustomerID": "17850", "Country": "United Kingdom"},
        {"InvoiceNo": "537266", "StockCode": "84879", "Description": "ASSORTED COLOUR BIRD ORNAMENT", "Quantity": 32, "InvoiceDate": "2025-01-12 08:34:00", "UnitPrice": 1.69, "CustomerID": "13047", "Country": "United Kingdom"},
        {"InvoiceNo": "537267", "StockCode": "22960", "Description": "JAM MAKING SET WITH JARS", "Quantity": 6, "InvoiceDate": "2025-01-13 08:34:00", "UnitPrice": 4.25, "CustomerID": "13047", "Country": "United Kingdom"},
        {"InvoiceNo": "537268", "StockCode": "21175", "Description": "REGENCY TEA PLATE PINK", "Quantity": 10, "InvoiceDate": "2025-01-14 10:02:00", "UnitPrice": 0.55, "CustomerID": "17850", "Country": "United Kingdom"},
        {"InvoiceNo": "537269", "StockCode": "84970", "Description": "LUNCH BAG SUKI DESIGN", "Quantity": 24, "InvoiceDate": "2025-01-15 09:15:00", "UnitPrice": 3.75, "CustomerID": "15100", "Country": "United Kingdom"},
        {"InvoiceNo": "537270", "StockCode": "22423", "Description": "REGENCY CAKESTAND 3 TIER", "Quantity": 12, "InvoiceDate": "2025-01-16 11:45:00", "UnitPrice": 1.45, "CustomerID": "15100", "Country": "United Kingdom"},
        {"InvoiceNo": "C537264", "StockCode": "85123A", "Description": "WHITE HANGING HEART T-LIGHT HOLDER", "Quantity": -12, "InvoiceDate": "2025-01-17 14:02:00", "UnitPrice": 2.55, "CustomerID": "17850", "Country": "United Kingdom"},
        {"InvoiceNo": "C537267", "StockCode": "22960", "Description": "JAM MAKING SET WITH JARS", "Quantity": -6, "InvoiceDate": "2025-01-18 09:12:00", "UnitPrice": 4.25, "CustomerID": "13047", "Country": "United Kingdom"},
        {"InvoiceNo": "C537268", "StockCode": "21175", "Description": "REGENCY TEA PLATE PINK", "Quantity": -10, "InvoiceDate": "2025-01-19 16:38:00", "UnitPrice": 0.55, "CustomerID": "17850", "Country": "United Kingdom"},
    ],
    "negative quantities: C-cancellation invoices mixed into purchase demand",
    "ECM-GATE-02 blocker fails on Quantity <= 0; ECM-FIND-02 GMV erosion ~28%",
)

# ---------------------------------------------------------------------------
# Dataset 3: Kaggle Instacart Market Basket — multiple orders per user_id split
# randomly (missing customer entity grouping)
# ---------------------------------------------------------------------------
INSTACART_MARKET_BASKET = _entry(
    "instacart_market_basket",
    MERCHANDISING,
    [
        {"order_id": 4901, "user_id": 201, "order_number": 4, "order_dow": 2, "order_hour_of_day": 14, "days_since_prior_order": 7, "product_id": 49683, "add_to_cart_order": 1, "reordered": 1, "aisle_id": 83},
        {"order_id": 4901, "user_id": 201, "order_number": 4, "order_dow": 2, "order_hour_of_day": 14, "days_since_prior_order": 7, "product_id": 13176, "add_to_cart_order": 2, "reordered": 1, "aisle_id": 24},
        {"order_id": 4902, "user_id": 201, "order_number": 5, "order_dow": 3, "order_hour_of_day": 9, "days_since_prior_order": 5, "product_id": 21137, "add_to_cart_order": 1, "reordered": 0, "aisle_id": 24},
        {"order_id": 4903, "user_id": 201, "order_number": 6, "order_dow": 1, "order_hour_of_day": 16, "days_since_prior_order": 6, "product_id": 49683, "add_to_cart_order": 1, "reordered": 1, "aisle_id": 83},
        {"order_id": 4903, "user_id": 201, "order_number": 6, "order_dow": 1, "order_hour_of_day": 16, "days_since_prior_order": 6, "product_id": 47209, "add_to_cart_order": 2, "reordered": 0, "aisle_id": 83},
        {"order_id": 4904, "user_id": 202, "order_number": 1, "order_dow": 0, "order_hour_of_day": 10, "days_since_prior_order": 30, "product_id": 13176, "add_to_cart_order": 1, "reordered": 0, "aisle_id": 24},
        {"order_id": 4905, "user_id": 202, "order_number": 2, "order_dow": 0, "order_hour_of_day": 11, "days_since_prior_order": 14, "product_id": 13176, "add_to_cart_order": 1, "reordered": 1, "aisle_id": 24},
        {"order_id": 4905, "user_id": 202, "order_number": 2, "order_dow": 0, "order_hour_of_day": 11, "days_since_prior_order": 14, "product_id": 33120, "add_to_cart_order": 2, "reordered": 0, "aisle_id": 46},
        {"order_id": 4906, "user_id": 203, "order_number": 12, "order_dow": 5, "order_hour_of_day": 18, "days_since_prior_order": 7, "product_id": 49683, "add_to_cart_order": 1, "reordered": 1, "aisle_id": 83},
        {"order_id": 4907, "user_id": 203, "order_number": 13, "order_dow": 5, "order_hour_of_day": 18, "days_since_prior_order": 7, "product_id": 38691, "add_to_cart_order": 1, "reordered": 1, "aisle_id": 104},
        {"order_id": 4907, "user_id": 203, "order_number": 13, "order_dow": 5, "order_hour_of_day": 18, "days_since_prior_order": 7, "product_id": 26209, "add_to_cart_order": 2, "reordered": 0, "aisle_id": 120},
        {"order_id": 4908, "user_id": 204, "order_number": 1, "order_dow": 4, "order_hour_of_day": 12, "days_since_prior_order": 21, "product_id": 45007, "add_to_cart_order": 1, "reordered": 0, "aisle_id": 91},
    ],
    "missing customer_id grouping: orders of the same user_id would be split randomly",
    "ECM-GATE-06 flags user_id for GroupKFold; critical guidance mandates GroupKFold",
)

# ---------------------------------------------------------------------------
# Dataset 4: Criteo Display Ads Conversion (Criteo Display Advertising Challenge)
# — zero-inflated conversion target (only ~2% of impressions convert)
# ---------------------------------------------------------------------------
CRITEO_DISPLAY_ADS_CONVERSION = _entry(
    "criteo_display_ads_conversion",
    EXPERIMENTATION,
    [
        {"campaign_id": "CMP-7701", "ad_group_id": "AG-11", "user_id": "U-901", "ad_spend_usd": 3.42, "impressions": 1840, "click": 0, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "mobile", "banner_position": 2},
        {"campaign_id": "CMP-7701", "ad_group_id": "AG-11", "user_id": "U-902", "ad_spend_usd": 2.98, "impressions": 1210, "click": 1, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "desktop", "banner_position": 1},
        {"campaign_id": "CMP-7701", "ad_group_id": "AG-11", "user_id": "U-903", "ad_spend_usd": 3.40, "impressions": 1580, "click": 1, "conversion": 1, "conversion_value_usd": 89.50, "roas": 26.3, "device_type": "mobile", "banner_position": 1},
        {"campaign_id": "CMP-7701", "ad_group_id": "AG-12", "user_id": "U-904", "ad_spend_usd": 1.86, "impressions": 940, "click": 0, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "tablet", "banner_position": 3},
        {"campaign_id": "CMP-7702", "ad_group_id": "AG-13", "user_id": "U-905", "ad_spend_usd": 4.15, "impressions": 2210, "click": 0, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "mobile", "banner_position": 2},
        {"campaign_id": "CMP-7702", "ad_group_id": "AG-13", "user_id": "U-906", "ad_spend_usd": 2.44, "impressions": 1130, "click": 1, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "desktop", "banner_position": 1},
        {"campaign_id": "CMP-7702", "ad_group_id": "AG-13", "user_id": "U-907", "ad_spend_usd": 3.05, "impressions": 1670, "click": 0, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "mobile", "banner_position": 2},
        {"campaign_id": "CMP-7702", "ad_group_id": "AG-14", "user_id": "U-908", "ad_spend_usd": 5.20, "impressions": 2400, "click": 1, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "desktop", "banner_position": 1},
        {"campaign_id": "CMP-7703", "ad_group_id": "AG-15", "user_id": "U-909", "ad_spend_usd": 2.75, "impressions": 1390, "click": 0, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "mobile", "banner_position": 3},
        {"campaign_id": "CMP-7703", "ad_group_id": "AG-15", "user_id": "U-910", "ad_spend_usd": 3.18, "impressions": 1520, "click": 1, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "desktop", "banner_position": 2},
        {"campaign_id": "CMP-7703", "ad_group_id": "AG-15", "user_id": "U-911", "ad_spend_usd": 3.41, "impressions": 1710, "click": 1, "conversion": 1, "conversion_value_usd": 132.25, "roas": 38.8, "device_type": "mobile", "banner_position": 1},
        {"campaign_id": "CMP-7703", "ad_group_id": "AG-16", "user_id": "U-912", "ad_spend_usd": 1.99, "impressions": 980, "click": 0, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "tablet", "banner_position": 2},
        {"campaign_id": "CMP-7704", "ad_group_id": "AG-17", "user_id": "U-913", "ad_spend_usd": 4.60, "impressions": 2050, "click": 0, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "mobile", "banner_position": 1},
        {"campaign_id": "CMP-7704", "ad_group_id": "AG-17", "user_id": "U-914", "ad_spend_usd": 2.30, "impressions": 1090, "click": 0, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "desktop", "banner_position": 3},
        {"campaign_id": "CMP-7704", "ad_group_id": "AG-18", "user_id": "U-915", "ad_spend_usd": 3.80, "impressions": 1930, "click": 1, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "mobile", "banner_position": 2},
        {"campaign_id": "CMP-7704", "ad_group_id": "AG-18", "user_id": "U-916", "ad_spend_usd": 2.90, "impressions": 1450, "click": 0, "conversion": 0, "conversion_value_usd": 0.0, "roas": 0.0, "device_type": "desktop", "banner_position": 1},
    ],
    "zero-inflated conversion target: only 2/16 conversions (12.5% positive class)",
    "ECM-FIND-06 zero-inflation finding fires and prescribes hurdle models",
)

# ---------------------------------------------------------------------------
# Dataset 5: IBM Telco Customer Churn — post-churn cancellation leakage
# ---------------------------------------------------------------------------
TELCO_CUSTOMER_CHURN = _entry(
    "telco_customer_churn",
    RETENTION,
    [
        {"customer_id": "TEL-4401", "subscription_plan": "fiber_500_unlimited", "tenure_months": 62, "monthly_charges": 89.90, "total_charges": 5573.80, "payment_method": "credit_card_autopay", "internet_service": "fiber_optic", "phone_lines": 2, "senior_citizen": 0, "cancel_date": None, "churn_label": 0},
        {"customer_id": "TEL-4402", "subscription_plan": "dsl_standard", "tenure_months": 41, "monthly_charges": 59.40, "total_charges": 2435.40, "payment_method": "bank_transfer", "internet_service": "dsl", "phone_lines": 1, "senior_citizen": 0, "cancel_date": None, "churn_label": 0},
        {"customer_id": "TEL-4403", "subscription_plan": "fiber_500_unlimited", "tenure_months": 4, "monthly_charges": 94.20, "total_charges": 376.80, "payment_method": "electronic_check", "internet_service": "fiber_optic", "phone_lines": 1, "senior_citizen": 0, "cancel_date": "2025-04-30", "churn_label": 1},
        {"customer_id": "TEL-4404", "subscription_plan": "phone_only_basic", "tenure_months": 73, "monthly_charges": 24.90, "total_charges": 1817.70, "payment_method": "mailed_check", "internet_service": "none", "phone_lines": 1, "senior_citizen": 1, "cancel_date": None, "churn_label": 0},
        {"customer_id": "TEL-4405", "subscription_plan": "dsl_standard", "tenure_months": 9, "monthly_charges": 64.75, "total_charges": 582.75, "payment_method": "electronic_check", "internet_service": "dsl", "phone_lines": 1, "senior_citizen": 0, "cancel_date": "2025-05-02", "churn_label": 1},
        {"customer_id": "TEL-4406", "subscription_plan": "fiber_1gig_premium", "tenure_months": 28, "monthly_charges": 112.30, "total_charges": 3144.40, "payment_method": "credit_card_autopay", "internet_service": "fiber_optic", "phone_lines": 3, "senior_citizen": 0, "cancel_date": None, "churn_label": 0},
        {"customer_id": "TEL-4407", "subscription_plan": "dsl_standard", "tenure_months": 55, "monthly_charges": 56.10, "total_charges": 3085.50, "payment_method": "bank_transfer", "internet_service": "dsl", "phone_lines": 2, "senior_citizen": 0, "cancel_date": None, "churn_label": 0},
        {"customer_id": "TEL-4408", "subscription_plan": "phone_only_basic", "tenure_months": 6, "monthly_charges": 19.95, "total_charges": 119.70, "payment_method": "mailed_check", "internet_service": "none", "phone_lines": 1, "senior_citizen": 1, "cancel_date": "2025-03-18", "churn_label": 1},
        {"customer_id": "TEL-4409", "subscription_plan": "fiber_500_unlimited", "tenure_months": 47, "monthly_charges": 86.40, "total_charges": 4060.80, "payment_method": "credit_card_autopay", "internet_service": "fiber_optic", "phone_lines": 2, "senior_citizen": 0, "cancel_date": None, "churn_label": 0},
        {"customer_id": "TEL-4410", "subscription_plan": "dsl_standard", "tenure_months": 12, "monthly_charges": 61.25, "total_charges": 735.00, "payment_method": "electronic_check", "internet_service": "dsl", "phone_lines": 1, "senior_citizen": 0, "cancel_date": None, "churn_label": 0},
        {"customer_id": "TEL-4411", "subscription_plan": "fiber_1gig_premium", "tenure_months": 35, "monthly_charges": 108.90, "total_charges": 3811.50, "payment_method": "credit_card_autopay", "internet_service": "fiber_optic", "phone_lines": 2, "senior_citizen": 0, "cancel_date": None, "churn_label": 0},
        {"customer_id": "TEL-4412", "subscription_plan": "phone_only_basic", "tenure_months": 69, "monthly_charges": 21.50, "total_charges": 1483.50, "payment_method": "mailed_check", "internet_service": "none", "phone_lines": 1, "senior_citizen": 1, "cancel_date": None, "churn_label": 0},
    ],
    "post-outcome leakage: cancel_date (only populated after churn) kept as feature",
    "ECM-GATE-01 blocker fails on cancel_date",
)

# ---------------------------------------------------------------------------
# Dataset 6: A/B checkout clickstream with SRM — 55/45 arm split + unfiltered
# bot/crawler user-agents (asymmetric bot traffic caused the SRM)
# ---------------------------------------------------------------------------
AB_TEST_CLICKSTREAM_SRM = _entry(
    "ab_test_clickstream_srm",
    EXPERIMENTATION,
    [
        {"session_id": "S-41001", "user_id": "U-7001", "experiment_id": "EXP-CK9", "variant": "treatment", "device_type": "mobile", "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) Safari/604.1", "page_views": 14, "session_events": 22, "session_duration_sec": 340, "pre_exp_gmv_30d": 92.50, "cuped_adjusted_gmv": 88.20, "converted": 1},
        {"session_id": "S-41002", "user_id": "U-7002", "experiment_id": "EXP-CK9", "variant": "control", "device_type": "desktop", "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/121.0.0.0", "page_views": 11, "session_events": 18, "session_duration_sec": 410, "pre_exp_gmv_30d": 45.00, "cuped_adjusted_gmv": 42.10, "converted": 0},
        {"session_id": "S-41003", "user_id": "U-7003", "experiment_id": "EXP-CK9", "variant": "treatment", "device_type": "desktop", "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_3) Safari/17.3", "page_views": 9, "session_events": 15, "session_duration_sec": 285, "pre_exp_gmv_30d": 130.40, "cuped_adjusted_gmv": 126.90, "converted": 1},
        {"session_id": "S-41004", "user_id": "U-7004", "experiment_id": "EXP-CK9", "variant": "control", "device_type": "mobile", "user_agent": "Mozilla/5.0 (Linux; Android 14) Chrome/121.0.0.0", "page_views": 7, "session_events": 12, "session_duration_sec": 190, "pre_exp_gmv_30d": 0.0, "cuped_adjusted_gmv": 0.0, "converted": 0},
        {"session_id": "S-41005", "user_id": "U-7005", "experiment_id": "EXP-CK9", "variant": "treatment", "device_type": "mobile", "user_agent": "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)", "page_views": 720, "session_events": 645, "session_duration_sec": 12, "pre_exp_gmv_30d": 0.0, "cuped_adjusted_gmv": 0.0, "converted": 0},
        {"session_id": "S-41006", "user_id": "U-7006", "experiment_id": "EXP-CK9", "variant": "control", "device_type": "desktop", "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Edge/121.0.0.0", "page_views": 13, "session_events": 21, "session_duration_sec": 520, "pre_exp_gmv_30d": 76.80, "cuped_adjusted_gmv": 71.40, "converted": 1},
        {"session_id": "S-41007", "user_id": "U-7007", "experiment_id": "EXP-CK9", "variant": "treatment", "device_type": "mobile", "user_agent": "Mozilla/5.0 (iPad; CPU OS 17_3 like Mac OS X) Safari/604.1", "page_views": 10, "session_events": 17, "session_duration_sec": 305, "pre_exp_gmv_30d": 58.20, "cuped_adjusted_gmv": 55.00, "converted": 0},
        {"session_id": "S-41008", "user_id": "U-7008", "experiment_id": "EXP-CK9", "variant": "control", "device_type": "desktop", "user_agent": "Mozilla/5.0 (X11; Linux x86_64) Firefox/122.0", "page_views": 8, "session_events": 14, "session_duration_sec": 245, "pre_exp_gmv_30d": 21.00, "cuped_adjusted_gmv": 19.80, "converted": 0},
        {"session_id": "S-41009", "user_id": "U-7009", "experiment_id": "EXP-CK9", "variant": "treatment", "device_type": "mobile", "user_agent": "python-requests/2.31.0", "page_views": 610, "session_events": 540, "session_duration_sec": 8, "pre_exp_gmv_30d": 0.0, "cuped_adjusted_gmv": 0.0, "converted": 0},
        {"session_id": "S-41010", "user_id": "U-7010", "experiment_id": "EXP-CK9", "variant": "control", "device_type": "mobile", "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 16_6 like Mac OS X) Safari/604.1", "page_views": 12, "session_events": 19, "session_duration_sec": 375, "pre_exp_gmv_30d": 103.60, "cuped_adjusted_gmv": 99.10, "converted": 1},
        {"session_id": "S-41011", "user_id": "U-7011", "experiment_id": "EXP-CK9", "variant": "treatment", "device_type": "desktop", "user_agent": "Mozilla/5.0 HeadlessChrome/121.0.5875.92", "page_views": 880, "session_events": 910, "session_duration_sec": 21, "pre_exp_gmv_30d": 0.0, "cuped_adjusted_gmv": 0.0, "converted": 0},
        {"session_id": "S-41012", "user_id": "U-7012", "experiment_id": "EXP-CK9", "variant": "treatment", "device_type": "desktop", "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0", "page_views": 15, "session_events": 26, "session_duration_sec": 640, "pre_exp_gmv_30d": 87.30, "cuped_adjusted_gmv": 83.90, "converted": 1},
        {"session_id": "S-41013", "user_id": "U-7013", "experiment_id": "EXP-CK9", "variant": "control", "device_type": "mobile", "user_agent": "Mozilla/5.0 (Android 13; SM-G991B) Chrome/121.0.0.0", "page_views": 6, "session_events": 10, "session_duration_sec": 150, "pre_exp_gmv_30d": 12.50, "cuped_adjusted_gmv": 11.90, "converted": 0},
        {"session_id": "S-41014", "user_id": "U-7014", "experiment_id": "EXP-CK9", "variant": "treatment", "device_type": "mobile", "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_2 like Mac OS X) Safari/604.1", "page_views": 9, "session_events": 16, "session_duration_sec": 280, "pre_exp_gmv_30d": 64.90, "cuped_adjusted_gmv": 62.10, "converted": 0},
        {"session_id": "S-41015", "user_id": "U-7015", "experiment_id": "EXP-CK9", "variant": "control", "device_type": "desktop", "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_6) Chrome/121.0.0.0", "page_views": 16, "session_events": 27, "session_duration_sec": 705, "pre_exp_gmv_30d": 141.20, "cuped_adjusted_gmv": 137.40, "converted": 1},
        {"session_id": "S-41016", "user_id": "U-7016", "experiment_id": "EXP-CK9", "variant": "control", "device_type": "mobile", "user_agent": "Mozilla/5.0 (Linux; Android 12) Chrome/120.0.0.0", "page_views": 5, "session_events": 8, "session_duration_sec": 95, "pre_exp_gmv_30d": 0.0, "cuped_adjusted_gmv": 0.0, "converted": 0},
        {"session_id": "S-41017", "user_id": "U-7017", "experiment_id": "EXP-CK9", "variant": "treatment", "device_type": "desktop", "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/121.0.0.0", "page_views": 11, "session_events": 20, "session_duration_sec": 430, "pre_exp_gmv_30d": 33.40, "cuped_adjusted_gmv": 31.20, "converted": 0},
        {"session_id": "S-41018", "user_id": "U-7018", "experiment_id": "EXP-CK9", "variant": "control", "device_type": "mobile", "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_1 like Mac OS X) Safari/604.1", "page_views": 8, "session_events": 13, "session_duration_sec": 210, "pre_exp_gmv_30d": 52.70, "cuped_adjusted_gmv": 50.30, "converted": 0},
        {"session_id": "S-41019", "user_id": "U-7019", "experiment_id": "EXP-CK9", "variant": "treatment", "device_type": "mobile", "user_agent": "Mozilla/5.0 (Android 14; Pixel 8) Chrome/121.0.0.0", "page_views": 13, "session_events": 23, "session_duration_sec": 490, "pre_exp_gmv_30d": 118.90, "cuped_adjusted_gmv": 114.60, "converted": 1},
        {"session_id": "S-41020", "user_id": "U-7020", "experiment_id": "EXP-CK9", "variant": "control", "device_type": "desktop", "user_agent": "Mozilla/5.0 (Windows NT 11.0; Win64; x64) Firefox/122.0", "page_views": 7, "session_events": 11, "session_duration_sec": 165, "pre_exp_gmv_30d": 28.60, "cuped_adjusted_gmv": 27.10, "converted": 0},
    ],
    "SRM 55/45 arm split (asymmetric crawler traffic) + unfiltered bot user-agents",
    "ECM-GATE-03 SRM blocker fails via metadata srm_p_value; ECM-GATE-05 flags user_agent",
    metadata={
        "srm_p_value": 2.4e-17,
        "srm_note": "full-population Pearson chi-square over 180,000 sessions: observed 55/45 split vs expected 50/50",
    },
)

# ---------------------------------------------------------------------------
# Dataset 7: Multi-touch attribution log — duplicate touch row (ETL re-join
# double ingestion) that double-counts attributed GMV
# ---------------------------------------------------------------------------
MARKETING_MULTI_TOUCH_ATTRIBUTION = _entry(
    "marketing_multi_touch_attribution",
    EXPERIMENTATION,
    [
        {"order_id": "ORD-7071", "touch_id": "TCH-01", "user_cookie_id": "CK-881", "campaign_id": "CMP-MT1", "first_touch_utm": "meta_prospecting", "last_touch_utm": "google_brand", "marketing_touches": 5, "cac_spend_usd": 42.30, "attributed_gmv_7d": 115.00, "converting_touch": 1},
        {"order_id": "ORD-7071", "touch_id": "TCH-02", "user_cookie_id": "CK-881", "campaign_id": "CMP-MT1", "first_touch_utm": "meta_prospecting", "last_touch_utm": "google_brand", "marketing_touches": 5, "cac_spend_usd": 18.75, "attributed_gmv_7d": 96.40, "converting_touch": 0},
        {"order_id": "ORD-7071", "touch_id": "TCH-02", "user_cookie_id": "CK-881", "campaign_id": "CMP-MT1", "first_touch_utm": "meta_prospecting", "last_touch_utm": "google_brand", "marketing_touches": 5, "cac_spend_usd": 18.75, "attributed_gmv_7d": 96.40, "converting_touch": 0},
        {"order_id": "ORD-7072", "touch_id": "TCH-03", "user_cookie_id": "CK-882", "campaign_id": "CMP-MT2", "first_touch_utm": "tiktok_video", "last_touch_utm": "email_vip", "marketing_touches": 7, "cac_spend_usd": 68.10, "attributed_gmv_7d": 75.00, "converting_touch": 1},
        {"order_id": "ORD-7072", "touch_id": "TCH-04", "user_cookie_id": "CK-882", "campaign_id": "CMP-MT2", "first_touch_utm": "tiktok_video", "last_touch_utm": "email_vip", "marketing_touches": 7, "cac_spend_usd": 12.40, "attributed_gmv_7d": 0.00, "converting_touch": 0},
        {"order_id": "ORD-7073", "touch_id": "TCH-05", "user_cookie_id": "CK-883", "campaign_id": "CMP-MT3", "first_touch_utm": "organic_seo", "last_touch_utm": "direct", "marketing_touches": 1, "cac_spend_usd": 5.20, "attributed_gmv_7d": 140.00, "converting_touch": 1},
        {"order_id": "ORD-7074", "touch_id": "TCH-06", "user_cookie_id": "CK-884", "campaign_id": "CMP-MT2", "first_touch_utm": "meta_retargeting", "last_touch_utm": "meta_retargeting", "marketing_touches": 4, "cac_spend_usd": 33.90, "attributed_gmv_7d": 0.00, "converting_touch": 0},
        {"order_id": "ORD-7075", "touch_id": "TCH-07", "user_cookie_id": "CK-885", "campaign_id": "CMP-MT4", "first_touch_utm": "google_brand", "last_touch_utm": "affiliate_blog", "marketing_touches": 3, "cac_spend_usd": 21.60, "attributed_gmv_7d": 88.25, "converting_touch": 1},
        {"order_id": "ORD-7075", "touch_id": "TCH-08", "user_cookie_id": "CK-885", "campaign_id": "CMP-MT4", "first_touch_utm": "google_brand", "last_touch_utm": "affiliate_blog", "marketing_touches": 3, "cac_spend_usd": 9.80, "attributed_gmv_7d": 0.00, "converting_touch": 0},
        {"order_id": "ORD-7076", "touch_id": "TCH-09", "user_cookie_id": "CK-886", "campaign_id": "CMP-MT1", "first_touch_utm": "pinterest_pin", "last_touch_utm": "pinterest_pin", "marketing_touches": 2, "cac_spend_usd": 15.10, "attributed_gmv_7d": 52.75, "converting_touch": 1},
    ],
    "duplicate touch/order_id row: TCH-02 double-logged by ETL re-join inflating GMV",
    "ECM-FIND-07 duplicate row finding fires on the order_id key",
)

# ---------------------------------------------------------------------------
# Dataset 8: Kaggle Black Friday purchases — mixed currencies (INR/USD/BRL/EUR)
# summed without FX normalization
# ---------------------------------------------------------------------------
BLACK_FRIDAY_PURCHASES = _entry(
    "black_friday_purchases",
    MERCHANDISING,
    [
        {"user_id": 100001, "product_id": "P0012690421", "gender": "M", "age": "26-35", "occupation": 12, "city_category": "B", "stay_in_city_years": "2", "marital_status": 0, "product_category": 3, "quantity": 2, "unit_price": 2499.50, "purchase_amount": "₹4,999.00", "currency": "INR"},
        {"user_id": 100001, "product_id": "P0028364211", "gender": "M", "age": "26-35", "occupation": 12, "city_category": "B", "stay_in_city_years": "2", "marital_status": 0, "product_category": 1, "quantity": 1, "unit_price": 15999.00, "purchase_amount": "₹15,999.00", "currency": "INR"},
        {"user_id": 100002, "product_id": "P0012690421", "gender": "F", "age": "36-45", "occupation": 7, "city_category": "C", "stay_in_city_years": "4+", "marital_status": 1, "product_category": 3, "quantity": 1, "unit_price": 29.99, "purchase_amount": "$29.99", "currency": "USD"},
        {"user_id": 100002, "product_id": "P0005284217", "gender": "F", "age": "36-45", "occupation": 7, "city_category": "C", "stay_in_city_years": "4+", "marital_status": 1, "product_category": 5, "quantity": 3, "unit_price": 19.99, "purchase_amount": "$59.97", "currency": "USD"},
        {"user_id": 100003, "product_id": "P0019090213", "gender": "M", "age": "18-25", "occupation": 4, "city_category": "A", "stay_in_city_years": "1", "marital_status": 0, "product_category": 8, "quantity": 1, "unit_price": 449.90, "purchase_amount": "R$449.90", "currency": "BRL"},
        {"user_id": 100003, "product_id": "P0028364211", "gender": "M", "age": "18-25", "occupation": 4, "city_category": "A", "stay_in_city_years": "1", "marital_status": 0, "product_category": 1, "quantity": 1, "unit_price": 899.00, "purchase_amount": "R$899.00", "currency": "BRL"},
        {"user_id": 100004, "product_id": "P0012690421", "gender": "F", "age": "46-55", "occupation": 17, "city_category": "B", "stay_in_city_years": "3", "marital_status": 1, "product_category": 3, "quantity": 2, "unit_price": 64.75, "purchase_amount": "€129.50", "currency": "EUR"},
        {"user_id": 100005, "product_id": "P0007198421", "gender": "M", "age": "26-35", "occupation": 1, "city_category": "A", "stay_in_city_years": "0", "marital_status": 0, "product_category": 2, "quantity": 1, "unit_price": 3199.00, "purchase_amount": "₹3,199.00", "currency": "INR"},
        {"user_id": 100006, "product_id": "P0028364211", "gender": "F", "age": "36-45", "occupation": 20, "city_category": "C", "stay_in_city_years": "2", "marital_status": 0, "product_category": 1, "quantity": 2, "unit_price": 89.99, "purchase_amount": "$179.98", "currency": "USD"},
        {"user_id": 100007, "product_id": "P0019090213", "gender": "M", "age": "55+", "occupation": 9, "city_category": "B", "stay_in_city_years": "4+", "marital_status": 1, "product_category": 8, "quantity": 2, "unit_price": 129.90, "purchase_amount": "R$259.80", "currency": "BRL"},
        {"user_id": 100008, "product_id": "P0005284217", "gender": "F", "age": "18-25", "occupation": 14, "city_category": "A", "stay_in_city_years": "1", "marital_status": 0, "product_category": 5, "quantity": 4, "unit_price": 24.50, "purchase_amount": "€98.00", "currency": "EUR"},
        {"user_id": 100009, "product_id": "P0007198421", "gender": "M", "age": "46-55", "occupation": 6, "city_category": "C", "stay_in_city_years": "3", "marital_status": 1, "product_category": 2, "quantity": 2, "unit_price": 499.00, "purchase_amount": "₹998.00", "currency": "INR"},
    ],
    "currency mix without normalization: INR/USD/BRL/EUR amounts summed as one currency",
    "ECM-FIND-08 mixed-currency finding fires on currency/purchase_amount",
)

# ---------------------------------------------------------------------------
# Dataset 9: Amazon product reviews — exact duplicate review rows
# (double-ingested ETL) inflating review counts
# ---------------------------------------------------------------------------
AMAZON_PRODUCT_REVIEWS = _entry(
    "amazon_product_reviews",
    MERCHANDISING,
    [
        {"review_id": "R3PD4ZCJ4QXWO", "order_id": "ORD-9001", "customer_id": "CUST-551", "asin": "B08N5WRWNW", "product_title": "Echo Dot 4th Gen Smart Speaker", "star_rating": 5, "verified_purchase": 1, "helpful_votes": 12, "review_date": "2025-02-14", "product_category": "smart_home", "return_rate_pct": 3.2},
        {"review_id": "R3PD4ZCJ4QXWO", "order_id": "ORD-9001", "customer_id": "CUST-551", "asin": "B08N5WRWNW", "product_title": "Echo Dot 4th Gen Smart Speaker", "star_rating": 5, "verified_purchase": 1, "helpful_votes": 12, "review_date": "2025-02-14", "product_category": "smart_home", "return_rate_pct": 3.2},
        {"review_id": "R1A2B3C4D5E6F", "order_id": "ORD-9002", "customer_id": "CUST-552", "asin": "B08N5WRWNW", "product_title": "Echo Dot 4th Gen Smart Speaker", "star_rating": 2, "verified_purchase": 1, "helpful_votes": 4, "review_date": "2025-02-16", "product_category": "smart_home", "return_rate_pct": 3.2},
        {"review_id": "R2X9Y8Z7W6V5U", "order_id": "ORD-9003", "customer_id": "CUST-553", "asin": "B07ZPKN6YR", "product_title": "Noise Cancelling Headphones", "star_rating": 4, "verified_purchase": 1, "helpful_votes": 7, "review_date": "2025-02-17", "product_category": "electronics", "return_rate_pct": 4.5},
        {"review_id": "R5K4J3H2G1F0D", "order_id": "ORD-9004", "customer_id": "CUST-554", "asin": "B07ZPKN6YR", "product_title": "Noise Cancelling Headphones", "star_rating": 1, "verified_purchase": 0, "helpful_votes": 22, "review_date": "2025-02-18", "product_category": "electronics", "return_rate_pct": 4.5},
        {"review_id": "R9S8A7B6C5D4E", "order_id": "ORD-9005", "customer_id": "CUST-555", "asin": "B09G9FPHY6", "product_title": "4K Action Camera", "star_rating": 3, "verified_purchase": 1, "helpful_votes": 2, "review_date": "2025-02-20", "product_category": "electronics", "return_rate_pct": 11.8},
        {"review_id": "R6T5R4E3W2Q1P", "order_id": "ORD-9006", "customer_id": "CUST-556", "asin": "B08N5WRWNW", "product_title": "Echo Dot 4th Gen Smart Speaker", "star_rating": 5, "verified_purchase": 1, "helpful_votes": 9, "review_date": "2025-02-21", "product_category": "smart_home", "return_rate_pct": 3.2},
        {"review_id": "R7U6Y5T4R3E2W", "order_id": "ORD-9007", "customer_id": "CUST-557", "asin": "B09G9FPHY6", "product_title": "4K Action Camera", "star_rating": 4, "verified_purchase": 1, "helpful_votes": 5, "review_date": "2025-02-23", "product_category": "electronics", "return_rate_pct": 11.8},
        {"review_id": "R3ED2C1V0B9N8", "order_id": "ORD-9008", "customer_id": "CUST-558", "asin": "B07ZPKN6YR", "product_title": "Noise Cancelling Headphones", "star_rating": 2, "verified_purchase": 1, "helpful_votes": 1, "review_date": "2025-02-25", "product_category": "electronics", "return_rate_pct": 4.5},
        {"review_id": "R8I7O6P5L4K3J", "order_id": "ORD-9009", "customer_id": "CUST-559", "asin": "B08N5WRWNW", "product_title": "Echo Dot 4th Gen Smart Speaker", "star_rating": 4, "verified_purchase": 0, "helpful_votes": 3, "review_date": "2025-02-27", "product_category": "smart_home", "return_rate_pct": 3.2},
        {"review_id": "R4M3N2B1V6C7X", "order_id": "ORD-9010", "customer_id": "CUST-551", "asin": "B09G9FPHY6", "product_title": "4K Action Camera", "star_rating": 5, "verified_purchase": 1, "helpful_votes": 14, "review_date": "2025-03-01", "product_category": "electronics", "return_rate_pct": 11.8},
        {"review_id": "R2Q1W3E4R5T6Y", "order_id": "ORD-9011", "customer_id": "CUST-552", "asin": "B07ZPKN6YR", "product_title": "Noise Cancelling Headphones", "star_rating": 3, "verified_purchase": 1, "helpful_votes": 6, "review_date": "2025-03-03", "product_category": "electronics", "return_rate_pct": 4.5},
    ],
    "duplicate order/review records: identical review row double-ingested",
    "ECM-FIND-07 duplicate row finding fires on the review_id key",
)

# ---------------------------------------------------------------------------
# Dataset 10: BG/NBD + Gamma-Gamma customer CLV table — naive linear CLV
# extrapolation column present alongside probabilistic BG/NBD outputs
# ---------------------------------------------------------------------------
BG_NBD_CUSTOMER_CLV = _entry(
    "bg_nbd_customer_clv",
    RETENTION,
    [
        {"customer_id": "CLV-001", "recency_days": 14, "purchase_frequency_12m": 11, "monetary_spend_12m": 1240.50, "T_observation_days": 350, "avg_order_value_usd": 112.77, "clv_naive_linear_12m": 3550.00, "predicted_purchases_bg_nbd_30d": 1.12, "expected_clv_bg_nbd_gamma_gamma_12m": 1420.00, "is_repeat_buyer_90d": 1},
        {"customer_id": "CLV-002", "recency_days": 4, "purchase_frequency_12m": 18, "monetary_spend_12m": 2610.00, "T_observation_days": 360, "avg_order_value_usd": 145.00, "clv_naive_linear_12m": 5220.00, "predicted_purchases_bg_nbd_30d": 1.55, "expected_clv_bg_nbd_gamma_gamma_12m": 2245.00, "is_repeat_buyer_90d": 1},
        {"customer_id": "CLV-003", "recency_days": 45, "purchase_frequency_12m": 3, "monetary_spend_12m": 210.00, "T_observation_days": 340, "avg_order_value_usd": 70.00, "clv_naive_linear_12m": 630.00, "predicted_purchases_bg_nbd_30d": 0.24, "expected_clv_bg_nbd_gamma_gamma_12m": 145.00, "is_repeat_buyer_90d": 0},
        {"customer_id": "CLV-004", "recency_days": 12, "purchase_frequency_12m": 9, "monetary_spend_12m": 980.00, "T_observation_days": 355, "avg_order_value_usd": 108.89, "clv_naive_linear_12m": 2940.00, "predicted_purchases_bg_nbd_30d": 0.86, "expected_clv_bg_nbd_gamma_gamma_12m": 1120.00, "is_repeat_buyer_90d": 1},
        {"customer_id": "CLV-005", "recency_days": 120, "purchase_frequency_12m": 2, "monetary_spend_12m": 88.00, "T_observation_days": 330, "avg_order_value_usd": 44.00, "clv_naive_linear_12m": 176.00, "predicted_purchases_bg_nbd_30d": 0.08, "expected_clv_bg_nbd_gamma_gamma_12m": 38.00, "is_repeat_buyer_90d": 0},
        {"customer_id": "CLV-006", "recency_days": 8, "purchase_frequency_12m": 14, "monetary_spend_12m": 1820.00, "T_observation_days": 365, "avg_order_value_usd": 130.00, "clv_naive_linear_12m": 3640.00, "predicted_purchases_bg_nbd_30d": 1.31, "expected_clv_bg_nbd_gamma_gamma_12m": 1810.00, "is_repeat_buyer_90d": 1},
        {"customer_id": "CLV-007", "recency_days": 210, "purchase_frequency_12m": 1, "monetary_spend_12m": 62.50, "T_observation_days": 310, "avg_order_value_usd": 62.50, "clv_naive_linear_12m": 62.50, "predicted_purchases_bg_nbd_30d": 0.02, "expected_clv_bg_nbd_gamma_gamma_12m": 12.00, "is_repeat_buyer_90d": 0},
        {"customer_id": "CLV-008", "recency_days": 22, "purchase_frequency_12m": 6, "monetary_spend_12m": 540.00, "T_observation_days": 345, "avg_order_value_usd": 90.00, "clv_naive_linear_12m": 1080.00, "predicted_purchases_bg_nbd_30d": 0.52, "expected_clv_bg_nbd_gamma_gamma_12m": 640.00, "is_repeat_buyer_90d": 1},
        {"customer_id": "CLV-009", "recency_days": 5, "purchase_frequency_12m": 21, "monetary_spend_12m": 3890.00, "T_observation_days": 362, "avg_order_value_usd": 185.24, "clv_naive_linear_12m": 8180.00, "predicted_purchases_bg_nbd_30d": 1.92, "expected_clv_bg_nbd_gamma_gamma_12m": 3480.00, "is_repeat_buyer_90d": 1},
        {"customer_id": "CLV-010", "recency_days": 60, "purchase_frequency_12m": 4, "monetary_spend_12m": 310.00, "T_observation_days": 350, "avg_order_value_usd": 77.50, "clv_naive_linear_12m": 930.00, "predicted_purchases_bg_nbd_30d": 0.33, "expected_clv_bg_nbd_gamma_gamma_12m": 240.00, "is_repeat_buyer_90d": 0},
        {"customer_id": "CLV-011", "recency_days": 280, "purchase_frequency_12m": 10, "monetary_spend_12m": 950.00, "T_observation_days": 365, "avg_order_value_usd": 95.00, "clv_naive_linear_12m": 2850.00, "predicted_purchases_bg_nbd_30d": 0.05, "expected_clv_bg_nbd_gamma_gamma_12m": 90.00, "is_repeat_buyer_90d": 0},
        {"customer_id": "CLV-012", "recency_days": 215, "purchase_frequency_12m": 15, "monetary_spend_12m": 1800.00, "T_observation_days": 360, "avg_order_value_usd": 120.00, "clv_naive_linear_12m": 5400.00, "predicted_purchases_bg_nbd_30d": 0.11, "expected_clv_bg_nbd_gamma_gamma_12m": 210.00, "is_repeat_buyer_90d": 0},
    ],
    "naive linear CLV: clv_naive_linear_12m extrapolates spend x 12 ignoring dropout "
    "(incl. two lapsed heavy buyers CLV-011/012 that the linear column still extrapolates)",
    "ECM-FIND-13 flags naive linear CLV and prescribes BG/NBD + Gamma-Gamma",
)

# ---------------------------------------------------------------------------
# Dataset 10b (Round 7): BG/NBD-shaped table at LINE-ITEM grain — the
# 'frequency' column counts line items per customer, and customers repeat
# across order lines. BG/NBD requires one row per customer with ORDER-keyed
# repeat frequency; line-level frequency data understate dropout (L10 F6).
# ---------------------------------------------------------------------------
BG_NBD_LINE_ITEM_GRAIN = _entry(
    "bg_nbd_line_item_grain",
    RETENTION,
    [
        {"customer_id": "LIG-001", "order_id": "ORD-7701", "product_id": "SKU-A", "line_item_frequency_12m": 3, "recency_days": 15, "T_observation_days": 350, "avg_order_value_usd": 95.00, "monetary_spend_12m": 285.00},
        {"customer_id": "LIG-001", "order_id": "ORD-7701", "product_id": "SKU-B", "line_item_frequency_12m": 3, "recency_days": 15, "T_observation_days": 350, "avg_order_value_usd": 95.00, "monetary_spend_12m": 285.00},
        {"customer_id": "LIG-001", "order_id": "ORD-7702", "product_id": "SKU-A", "line_item_frequency_12m": 3, "recency_days": 15, "T_observation_days": 350, "avg_order_value_usd": 95.00, "monetary_spend_12m": 285.00},
        {"customer_id": "LIG-002", "order_id": "ORD-7703", "product_id": "SKU-C", "line_item_frequency_12m": 2, "recency_days": 40, "T_observation_days": 340, "avg_order_value_usd": 70.00, "monetary_spend_12m": 140.00},
        {"customer_id": "LIG-002", "order_id": "ORD-7703", "product_id": "SKU-D", "line_item_frequency_12m": 2, "recency_days": 40, "T_observation_days": 340, "avg_order_value_usd": 70.00, "monetary_spend_12m": 140.00},
        {"customer_id": "LIG-003", "order_id": "ORD-7704", "product_id": "SKU-A", "line_item_frequency_12m": 5, "recency_days": 7, "T_observation_days": 360, "avg_order_value_usd": 130.00, "monetary_spend_12m": 650.00},
        {"customer_id": "LIG-003", "order_id": "ORD-7705", "product_id": "SKU-E", "line_item_frequency_12m": 5, "recency_days": 7, "T_observation_days": 360, "avg_order_value_usd": 130.00, "monetary_spend_12m": 650.00},
        {"customer_id": "LIG-003", "order_id": "ORD-7705", "product_id": "SKU-B", "line_item_frequency_12m": 5, "recency_days": 7, "T_observation_days": 360, "avg_order_value_usd": 130.00, "monetary_spend_12m": 650.00},
        {"customer_id": "LIG-004", "order_id": "ORD-7706", "product_id": "SKU-C", "line_item_frequency_12m": 1, "recency_days": 180, "T_observation_days": 330, "avg_order_value_usd": 50.00, "monetary_spend_12m": 50.00},
    ],
    "line-item grain: BG/NBD 'frequency' counted per line item and customers repeated across order lines "
    "(line-level frequency data understate dropout)",
    "ECM-FIND-15 fires with the GRAIN WARNING requiring order-keyed, one-row-per-customer input",
)

# ---------------------------------------------------------------------------
# Dataset 11: RFM customer segmentation — raw PII columns kept in the table
# ---------------------------------------------------------------------------
RFM_CUSTOMER_SEGMENTATION = _entry(
    "rfm_customer_segmentation",
    RETENTION,
    [
        {"customer_id": "RFM-001", "recency_days": 5, "frequency_orders": 18, "monetary_total_usd": 2450.00, "rfm_score": 555, "rfm_segment": "Champions", "last_order_date": "2025-05-11", "country": "Germany", "email_raw": "l.meyer@example.de", "phone_raw": "+49-151-23456789"},
        {"customer_id": "RFM-002", "recency_days": 12, "frequency_orders": 9, "monetary_total_usd": 980.00, "rfm_score": 454, "rfm_segment": "Loyal", "last_order_date": "2025-05-04", "country": "Germany", "email_raw": "a.schmidt@example.de", "phone_raw": "+49-170-98765432"},
        {"customer_id": "RFM-003", "recency_days": 45, "frequency_orders": 3, "monetary_total_usd": 210.00, "rfm_score": 343, "rfm_segment": "At Risk", "last_order_date": "2025-04-01", "country": "France", "email_raw": "p.dupont@example.fr", "phone_raw": "+33-6-12345678"},
        {"customer_id": "RFM-004", "recency_days": 2, "frequency_orders": 22, "monetary_total_usd": 3100.00, "rfm_score": 555, "rfm_segment": "Champions", "last_order_date": "2025-05-14", "country": "France", "email_raw": "c.moreau@example.fr", "phone_raw": "+33-7-87654321"},
        {"customer_id": "RFM-005", "recency_days": 120, "frequency_orders": 1, "monetary_total_usd": 62.50, "rfm_score": 211, "rfm_segment": "Hibernating", "last_order_date": "2025-01-14", "country": "Spain", "email_raw": "j.garcia@example.es", "phone_raw": "+34-600-112233"},
        {"customer_id": "RFM-006", "recency_days": 18, "frequency_orders": 7, "monetary_total_usd": 660.00, "rfm_score": 444, "rfm_segment": "Loyal", "last_order_date": "2025-04-28", "country": "Spain", "email_raw": "m.lopez@example.es", "phone_raw": "+34-611-445566"},
        {"customer_id": "RFM-007", "recency_days": 88, "frequency_orders": 2, "monetary_total_usd": 145.00, "rfm_score": 232, "rfm_segment": "At Risk", "last_order_date": "2025-02-16", "country": "Italy", "email_raw": "g.rossi@example.it", "phone_raw": "+39-320-778899"},
        {"customer_id": "RFM-008", "recency_days": 7, "frequency_orders": 15, "monetary_total_usd": 1890.00, "rfm_score": 545, "rfm_segment": "Champions", "last_order_date": "2025-05-09", "country": "Italy", "email_raw": "a.bianchi@example.it", "phone_raw": "+39-333-224466"},
        {"customer_id": "RFM-009", "recency_days": 31, "frequency_orders": 5, "monetary_total_usd": 420.00, "rfm_score": 433, "rfm_segment": "Potential Loyalist", "last_order_date": "2025-04-15", "country": "Netherlands", "email_raw": "k.jansen@example.nl", "phone_raw": "+31-6-23456789"},
        {"customer_id": "RFM-010", "recency_days": 150, "frequency_orders": 1, "monetary_total_usd": 45.00, "rfm_score": 111, "rfm_segment": "Lost", "last_order_date": "2024-12-15", "country": "Netherlands", "email_raw": "s.de.vries@example.nl", "phone_raw": "+31-6-98765432"},
    ],
    "raw PII columns (email_raw, phone_raw) kept in customer-level exports",
    "what_to_ignore matches email_raw and phone_raw as IGNORE_OR_DROP",
)

# ---------------------------------------------------------------------------
# Dataset 12: Cart abandonment clickstream funnel — session rows with NO
# timestamps (temporal cutoff impossible) + repeated sessions per customer
# ---------------------------------------------------------------------------
CART_ABANDONMENT_FUNNEL = _entry(
    "cart_abandonment_funnel",
    MERCHANDISING,
    [
        {"session_id": "SES-3301", "customer_id": "CUST-301", "device_type": "mobile", "traffic_source": "paid_search", "pdp_views": 12, "add_to_cart_count": 3, "checkout_started": 1, "payment_submitted": 1, "order_completed": 1},
        {"session_id": "SES-3302", "customer_id": "CUST-301", "device_type": "mobile", "traffic_source": "paid_search", "pdp_views": 8, "add_to_cart_count": 2, "checkout_started": 1, "payment_submitted": 0, "order_completed": 0},
        {"session_id": "SES-3303", "customer_id": "CUST-301", "device_type": "mobile", "traffic_source": "email", "pdp_views": 5, "add_to_cart_count": 1, "checkout_started": 0, "payment_submitted": 0, "order_completed": 0},
        {"session_id": "SES-3304", "customer_id": "CUST-302", "device_type": "desktop", "traffic_source": "organic", "pdp_views": 15, "add_to_cart_count": 4, "checkout_started": 1, "payment_submitted": 1, "order_completed": 1},
        {"session_id": "SES-3305", "customer_id": "CUST-302", "device_type": "desktop", "traffic_source": "organic", "pdp_views": 6, "add_to_cart_count": 1, "checkout_started": 0, "payment_submitted": 0, "order_completed": 0},
        {"session_id": "SES-3306", "customer_id": "CUST-303", "device_type": "mobile", "traffic_source": "social_organic", "pdp_views": 9, "add_to_cart_count": 3, "checkout_started": 1, "payment_submitted": 0, "order_completed": 0},
        {"session_id": "SES-3307", "customer_id": "CUST-304", "device_type": "desktop", "traffic_source": "direct", "pdp_views": 11, "add_to_cart_count": 2, "checkout_started": 1, "payment_submitted": 1, "order_completed": 1},
        {"session_id": "SES-3308", "customer_id": "CUST-304", "device_type": "desktop", "traffic_source": "email", "pdp_views": 4, "add_to_cart_count": 0, "checkout_started": 0, "payment_submitted": 0, "order_completed": 0},
        {"session_id": "SES-3309", "customer_id": "CUST-305", "device_type": "mobile", "traffic_source": "affiliate", "pdp_views": 18, "add_to_cart_count": 5, "checkout_started": 1, "payment_submitted": 0, "order_completed": 0},
        {"session_id": "SES-3310", "customer_id": "CUST-305", "device_type": "mobile", "traffic_source": "affiliate", "pdp_views": 7, "add_to_cart_count": 2, "checkout_started": 1, "payment_submitted": 1, "order_completed": 1},
        {"session_id": "SES-3311", "customer_id": "CUST-306", "device_type": "tablet", "traffic_source": "paid_search", "pdp_views": 10, "add_to_cart_count": 3, "checkout_started": 1, "payment_submitted": 0, "order_completed": 0},
        {"session_id": "SES-3312", "customer_id": "CUST-306", "device_type": "tablet", "traffic_source": "direct", "pdp_views": 3, "add_to_cart_count": 0, "checkout_started": 0, "payment_submitted": 0, "order_completed": 0},
    ],
    "missing session timestamps: no event_timestamp/session_start column at all",
    "ECM-FIND-12 missing-timestamps finding fires while ECM-GATE-06 still passes",
)

# ---------------------------------------------------------------------------
# Dataset 13: Cohort retention curves — recent cohorts right-censored
# (observed for fewer periods than mature cohorts)
# ---------------------------------------------------------------------------
COHORT_RETENTION_CURVES = _entry(
    "cohort_retention_curves",
    RETENTION,
    [
        {"cohort_month": "2025-01", "month_number": 1, "cohort_size": 480, "active_users": 480, "retention_rate": 100.0, "ltv_customer_cumulative": 42.10, "avg_order_value_usd": 42.10, "repeat_order_count": 0.0, "acquisition_channel": "paid_social"},
        {"cohort_month": "2025-01", "month_number": 2, "cohort_size": 480, "active_users": 192, "retention_rate": 40.0, "ltv_customer_cumulative": 58.60, "avg_order_value_usd": 41.25, "repeat_order_count": 0.38, "acquisition_channel": "paid_social"},
        {"cohort_month": "2025-01", "month_number": 3, "cohort_size": 480, "active_users": 118, "retention_rate": 24.6, "ltv_customer_cumulative": 66.40, "avg_order_value_usd": 40.80, "repeat_order_count": 0.55, "acquisition_channel": "paid_social"},
        {"cohort_month": "2025-01", "month_number": 4, "cohort_size": 480, "active_users": 96, "retention_rate": 20.0, "ltv_customer_cumulative": 72.90, "avg_order_value_usd": 40.20, "repeat_order_count": 0.71, "acquisition_channel": "paid_social"},
        {"cohort_month": "2025-01", "month_number": 5, "cohort_size": 480, "active_users": 82, "retention_rate": 17.1, "ltv_customer_cumulative": 78.30, "avg_order_value_usd": 39.60, "repeat_order_count": 0.84, "acquisition_channel": "paid_social"},
        {"cohort_month": "2025-01", "month_number": 6, "cohort_size": 480, "active_users": 71, "retention_rate": 14.8, "ltv_customer_cumulative": 82.70, "avg_order_value_usd": 39.10, "repeat_order_count": 0.95, "acquisition_channel": "paid_social"},
        {"cohort_month": "2025-02", "month_number": 1, "cohort_size": 510, "active_users": 510, "retention_rate": 100.0, "ltv_customer_cumulative": 39.80, "avg_order_value_usd": 39.80, "repeat_order_count": 0.0, "acquisition_channel": "paid_social"},
        {"cohort_month": "2025-02", "month_number": 2, "cohort_size": 510, "active_users": 209, "retention_rate": 41.0, "ltv_customer_cumulative": 55.10, "avg_order_value_usd": 39.20, "repeat_order_count": 0.39, "acquisition_channel": "paid_social"},
        {"cohort_month": "2025-02", "month_number": 3, "cohort_size": 510, "active_users": 126, "retention_rate": 24.7, "ltv_customer_cumulative": 62.30, "avg_order_value_usd": 38.75, "repeat_order_count": 0.57, "acquisition_channel": "paid_social"},
        {"cohort_month": "2025-03", "month_number": 1, "cohort_size": 605, "active_users": 605, "retention_rate": 100.0, "ltv_customer_cumulative": 37.90, "avg_order_value_usd": 37.90, "repeat_order_count": 0.0, "acquisition_channel": "influencer"},
        {"cohort_month": "2025-03", "month_number": 2, "cohort_size": 605, "active_users": 260, "retention_rate": 43.0, "ltv_customer_cumulative": 52.40, "avg_order_value_usd": 37.35, "repeat_order_count": 0.42, "acquisition_channel": "influencer"},
        {"cohort_month": "2025-04", "month_number": 1, "cohort_size": 702, "active_users": 702, "retention_rate": 100.0, "ltv_customer_cumulative": 36.50, "avg_order_value_usd": 36.50, "repeat_order_count": 0.0, "acquisition_channel": "influencer"},
        {"cohort_month": "2025-05", "month_number": 1, "cohort_size": 688, "active_users": 688, "retention_rate": 100.0, "ltv_customer_cumulative": 34.90, "avg_order_value_usd": 34.90, "repeat_order_count": 0.0, "acquisition_channel": "referral"},
    ],
    "right-censoring: recent cohorts observed for 1-3 periods vs 6 for mature cohorts",
    "ECM-FIND-09 right-censored cohort finding fires (4 censored cohorts)",
)

# ---------------------------------------------------------------------------
# Dataset 14: Returns & refunds (RMA) ledger — refunds exceeding the original
# order value (impossible double refunds)
# ---------------------------------------------------------------------------
RETURNS_AND_REFUNDS_LOG = _entry(
    "returns_and_refunds_log",
    MERCHANDISING,
    [
        {"rma_id": "RMA-8801", "order_id": "ORD-6601", "customer_id": "CUST-771", "item_category": "evening_dress", "order_gmv": 420.00, "refund_claimed_usd": 420.00, "days_to_return": 29, "historical_return_ratio": 0.88, "refund_method": "original_payment", "wardrobing_fraud_flag": 1},
        {"rma_id": "RMA-8802", "order_id": "ORD-6602", "customer_id": "CUST-771", "item_category": "designer_bag", "order_gmv": 680.00, "refund_claimed_usd": 680.00, "days_to_return": 28, "historical_return_ratio": 0.91, "refund_method": "original_payment", "wardrobing_fraud_flag": 1},
        {"rma_id": "RMA-8803", "order_id": "ORD-6603", "customer_id": "CUST-772", "item_category": "basic_tee", "order_gmv": 89.90, "refund_claimed_usd": 129.90, "days_to_return": 4, "historical_return_ratio": 0.08, "refund_method": "store_credit", "wardrobing_fraud_flag": 0},
        {"rma_id": "RMA-8804", "order_id": "ORD-6604", "customer_id": "CUST-773", "item_category": "running_shoes", "order_gmv": 149.50, "refund_claimed_usd": 199.00, "days_to_return": 6, "historical_return_ratio": 0.12, "refund_method": "original_payment", "wardrobing_fraud_flag": 0},
        {"rma_id": "RMA-8805", "order_id": "ORD-6605", "customer_id": "CUST-772", "item_category": "kitchen_appliance", "order_gmv": 95.00, "refund_claimed_usd": 25.00, "days_to_return": 3, "historical_return_ratio": 0.08, "refund_method": "partial_refund", "wardrobing_fraud_flag": 0},
        {"rma_id": "RMA-8806", "order_id": "ORD-6606", "customer_id": "CUST-774", "item_category": "wristwatch", "order_gmv": 150.00, "refund_claimed_usd": 0.00, "days_to_return": 12, "historical_return_ratio": 0.04, "refund_method": "denied_worn", "wardrobing_fraud_flag": 0},
        {"rma_id": "RMA-8807", "order_id": "ORD-6607", "customer_id": "CUST-773", "item_category": "bluetooth_speaker", "order_gmv": 210.00, "refund_claimed_usd": 90.00, "days_to_return": 9, "historical_return_ratio": 0.12, "refund_method": "partial_refund", "wardrobing_fraud_flag": 0},
        {"rma_id": "RMA-8808", "order_id": "ORD-6608", "customer_id": "CUST-775", "item_category": "winter_jacket", "order_gmv": 320.00, "refund_claimed_usd": 45.00, "days_to_return": 15, "historical_return_ratio": 0.06, "refund_method": "partial_refund", "wardrobing_fraud_flag": 0},
        {"rma_id": "RMA-8809", "order_id": "ORD-6609", "customer_id": "CUST-776", "item_category": "party_decoration", "order_gmv": 75.00, "refund_claimed_usd": 75.00, "days_to_return": 21, "historical_return_ratio": 0.22, "refund_method": "original_payment", "wardrobing_fraud_flag": 0},
        {"rma_id": "RMA-8810", "order_id": "ORD-6610", "customer_id": "CUST-775", "item_category": "bedding_set", "order_gmv": 260.00, "refund_claimed_usd": 130.00, "days_to_return": 11, "historical_return_ratio": 0.06, "refund_method": "partial_refund", "wardrobing_fraud_flag": 0},
    ],
    "impossible values: refund_claimed_usd exceeds order_gmv on 2 RMAs",
    "ECM-FIND-11 over-refund finding fires; ECM-FIND-02 GMV erosion ~70%",
)

# ---------------------------------------------------------------------------
# Dataset 15: Olist-style delivery SLA + post-delivery NPS/CSAT surveys —
# NPS score 11 outside the validated 0-10 scale
# ---------------------------------------------------------------------------
DELIVERY_NPS_CSAT = _entry(
    "delivery_nps_csat",
    RETENTION,
    [
        {"order_id": "ORD-5510", "customer_unique_id": "CU-9101", "carrier": "correios_express", "order_purchase_timestamp": "2025-04-01 09:15:00", "order_delivered_customer_date": "2025-04-04 14:30:00", "order_estimated_delivery_date": "2025-04-06 00:00:00", "delivery_delay_days": -2.0, "nps_score": 9, "csat_score": 5, "freight_value": 18.40},
        {"order_id": "ORD-5511", "customer_unique_id": "CU-9102", "carrier": "correios_express", "order_purchase_timestamp": "2025-04-02 11:40:00", "order_delivered_customer_date": "2025-04-08 10:05:00", "order_estimated_delivery_date": "2025-04-10 00:00:00", "delivery_delay_days": -2.0, "nps_score": 10, "csat_score": 5, "freight_value": 22.10},
        {"order_id": "ORD-5512", "customer_unique_id": "CU-9103", "carrier": "loggi_fast", "order_purchase_timestamp": "2025-04-03 15:22:00", "order_delivered_customer_date": "2025-04-05 09:48:00", "order_estimated_delivery_date": "2025-04-08 00:00:00", "delivery_delay_days": -3.0, "nps_score": 8, "csat_score": 4, "freight_value": 15.75},
        {"order_id": "ORD-5513", "customer_unique_id": "CU-9104", "carrier": "correios_express", "order_purchase_timestamp": "2025-04-04 18:05:00", "order_delivered_customer_date": "2025-04-16 17:20:00", "order_estimated_delivery_date": "2025-04-11 00:00:00", "delivery_delay_days": 5.5, "nps_score": 1, "csat_score": 1, "freight_value": 19.30},
        {"order_id": "ORD-5514", "customer_unique_id": "CU-9105", "carrier": "jadlog_econ", "order_purchase_timestamp": "2025-04-05 08:50:00", "order_delivered_customer_date": "2025-04-09 13:35:00", "order_estimated_delivery_date": "2025-04-12 00:00:00", "delivery_delay_days": -3.0, "nps_score": 7, "csat_score": 4, "freight_value": 12.90},
        {"order_id": "ORD-5515", "customer_unique_id": "CU-9106", "carrier": "jadlog_econ", "order_purchase_timestamp": "2025-04-06 10:15:00", "order_delivered_customer_date": "2025-04-18 16:40:00", "order_estimated_delivery_date": "2025-04-13 00:00:00", "delivery_delay_days": 5.0, "nps_score": 0, "csat_score": 1, "freight_value": 14.20},
        {"order_id": "ORD-5516", "customer_unique_id": "CU-9107", "carrier": "loggi_fast", "order_purchase_timestamp": "2025-04-07 13:30:00", "order_delivered_customer_date": "2025-04-10 11:25:00", "order_estimated_delivery_date": "2025-04-12 00:00:00", "delivery_delay_days": -2.0, "nps_score": 9, "csat_score": 5, "freight_value": 16.55},
        {"order_id": "ORD-5517", "customer_unique_id": "CU-9108", "carrier": "correios_express", "order_purchase_timestamp": "2025-04-08 09:05:00", "order_delivered_customer_date": "2025-04-14 10:10:00", "order_estimated_delivery_date": "2025-04-12 00:00:00", "delivery_delay_days": 2.5, "nps_score": 3, "csat_score": 2, "freight_value": 21.80},
        {"order_id": "ORD-5518", "customer_unique_id": "CU-9109", "carrier": "loggi_fast", "order_purchase_timestamp": "2025-04-09 16:45:00", "order_delivered_customer_date": "2025-04-12 15:55:00", "order_estimated_delivery_date": "2025-04-14 00:00:00", "delivery_delay_days": -2.0, "nps_score": 10, "csat_score": 5, "freight_value": 17.65},
        {"order_id": "ORD-5519", "customer_unique_id": "CU-9110", "carrier": "jadlog_econ", "order_purchase_timestamp": "2025-04-10 14:20:00", "order_delivered_customer_date": "2025-04-22 18:30:00", "order_estimated_delivery_date": "2025-04-17 00:00:00", "delivery_delay_days": 5.5, "nps_score": 2, "csat_score": 2, "freight_value": 13.40},
        {"order_id": "ORD-5520", "customer_unique_id": "CU-9111", "carrier": "correios_express", "order_purchase_timestamp": "2025-04-11 10:35:00", "order_delivered_customer_date": "2025-04-15 12:00:00", "order_estimated_delivery_date": "2025-04-16 00:00:00", "delivery_delay_days": -1.0, "nps_score": 11, "csat_score": 5, "freight_value": 20.05},
        {"order_id": "ORD-5521", "customer_unique_id": "CU-9112", "carrier": "loggi_fast", "order_purchase_timestamp": "2025-04-12 11:50:00", "order_delivered_customer_date": "2025-04-21 14:15:00", "order_estimated_delivery_date": "2025-04-18 00:00:00", "delivery_delay_days": 3.5, "nps_score": 1, "csat_score": 1, "freight_value": 18.95},
    ],
    "impossible values: nps_score = 11 outside the validated NPS 0-10 scale",
    "ECM-FIND-10 NPS scale violation fires; ECM-FIND-03 delivery cliff warns",
)

# ---------------------------------------------------------------------------
# Dataset 16: Multi-arm (3-way) promo experiment with full-population arm
# totals in metadata — 55/25/20 observed vs 50/25/25 expected allocation
# (SRM metadata contract: arm_counts + expected_allocation, exact chi-square
# for ANY arm count — replaces the old 2-arm-only placeholder)
# ---------------------------------------------------------------------------
MULTI_ARM_PROMO_SRM = _entry(
    "multi_arm_promo_srm",
    EXPERIMENTATION,
    [
        {"session_id": "PS-001", "user_id": "PU-001", "experiment_id": "EXP-PR3", "variant": "control", "device_type": "mobile", "promo_code": "NONE", "converted": 0, "order_value_usd": 0.0, "refund_rate_pct": 2.1, "checkout_latency_ms": 420},
        {"session_id": "PS-002", "user_id": "PU-002", "experiment_id": "EXP-PR3", "variant": "control", "device_type": "desktop", "promo_code": "NONE", "converted": 1, "order_value_usd": 118.50, "refund_rate_pct": 2.1, "checkout_latency_ms": 380},
        {"session_id": "PS-003", "user_id": "PU-003", "experiment_id": "EXP-PR3", "variant": "control", "device_type": "mobile", "promo_code": "NONE", "converted": 0, "order_value_usd": 0.0, "refund_rate_pct": 2.3, "checkout_latency_ms": 510},
        {"session_id": "PS-004", "user_id": "PU-004", "experiment_id": "EXP-PR3", "variant": "control", "device_type": "desktop", "promo_code": "NONE", "converted": 1, "order_value_usd": 96.20, "refund_rate_pct": 2.2, "checkout_latency_ms": 350},
        {"session_id": "PS-005", "user_id": "PU-005", "experiment_id": "EXP-PR3", "variant": "control", "device_type": "mobile", "promo_code": "NONE", "converted": 0, "order_value_usd": 0.0, "refund_rate_pct": 2.4, "checkout_latency_ms": 465},
        {"session_id": "PS-006", "user_id": "PU-006", "experiment_id": "EXP-PR3", "variant": "control", "device_type": "desktop", "promo_code": "NONE", "converted": 0, "order_value_usd": 0.0, "refund_rate_pct": 2.0, "checkout_latency_ms": 390},
        {"session_id": "PS-007", "user_id": "PU-007", "experiment_id": "EXP-PR3", "variant": "control", "device_type": "mobile", "promo_code": "NONE", "converted": 1, "order_value_usd": 134.75, "refund_rate_pct": 2.1, "checkout_latency_ms": 405},
        {"session_id": "PS-008", "user_id": "PU-008", "experiment_id": "EXP-PR3", "variant": "control", "device_type": "desktop", "promo_code": "NONE", "converted": 0, "order_value_usd": 0.0, "refund_rate_pct": 2.5, "checkout_latency_ms": 540},
        {"session_id": "PS-009", "user_id": "PU-009", "experiment_id": "EXP-PR3", "variant": "control", "device_type": "mobile", "promo_code": "NONE", "converted": 0, "order_value_usd": 0.0, "refund_rate_pct": 2.2, "checkout_latency_ms": 470},
        {"session_id": "PS-010", "user_id": "PU-010", "experiment_id": "EXP-PR3", "variant": "control", "device_type": "desktop", "promo_code": "NONE", "converted": 1, "order_value_usd": 87.90, "refund_rate_pct": 2.3, "checkout_latency_ms": 360},
        {"session_id": "PS-011", "user_id": "PU-011", "experiment_id": "EXP-PR3", "variant": "treatment_a", "device_type": "mobile", "promo_code": "PROMO10", "converted": 1, "order_value_usd": 79.80, "refund_rate_pct": 4.8, "checkout_latency_ms": 380},
        {"session_id": "PS-012", "user_id": "PU-012", "experiment_id": "EXP-PR3", "variant": "treatment_a", "device_type": "desktop", "promo_code": "PROMO10", "converted": 0, "order_value_usd": 0.0, "refund_rate_pct": 4.9, "checkout_latency_ms": 400},
        {"session_id": "PS-013", "user_id": "PU-013", "experiment_id": "EXP-PR3", "variant": "treatment_a", "device_type": "mobile", "promo_code": "PROMO10", "converted": 0, "order_value_usd": 0.0, "refund_rate_pct": 5.1, "checkout_latency_ms": 445},
        {"session_id": "PS-014", "user_id": "PU-014", "experiment_id": "EXP-PR3", "variant": "treatment_a", "device_type": "desktop", "promo_code": "PROMO10", "converted": 1, "order_value_usd": 112.40, "refund_rate_pct": 4.6, "checkout_latency_ms": 395},
        {"session_id": "PS-015", "user_id": "PU-015", "experiment_id": "EXP-PR3", "variant": "treatment_b", "device_type": "mobile", "promo_code": "FREESHIP", "converted": 0, "order_value_usd": 0.0, "refund_rate_pct": 3.0, "checkout_latency_ms": 350},
        {"session_id": "PS-016", "user_id": "PU-016", "experiment_id": "EXP-PR3", "variant": "treatment_b", "device_type": "desktop", "promo_code": "FREESHIP", "converted": 1, "order_value_usd": 145.30, "refund_rate_pct": 3.2, "checkout_latency_ms": 365},
        {"session_id": "PS-017", "user_id": "PU-017", "experiment_id": "EXP-PR3", "variant": "treatment_b", "device_type": "mobile", "promo_code": "FREESHIP", "converted": 0, "order_value_usd": 0.0, "refund_rate_pct": 3.1, "checkout_latency_ms": 410},
        {"session_id": "PS-018", "user_id": "PU-018", "experiment_id": "EXP-PR3", "variant": "treatment_b", "device_type": "desktop", "promo_code": "FREESHIP", "converted": 0, "order_value_usd": 0.0, "refund_rate_pct": 2.9, "checkout_latency_ms": 430},
    ],
    "multi-arm SRM 55/25/20: full-population arm_counts deviate from the 50/25/25 expected allocation",
    "ECM-GATE-03 blocker fires via the arm_counts/expected_allocation metadata contract with an exact 3-arm chi-square",
    metadata={
        "arm_counts": {"control": 99000, "treatment_a": 45000, "treatment_b": 36000},
        "expected_allocation": {"control": 0.50, "treatment_a": 0.25, "treatment_b": 0.25},
        "srm_note": "full-population arm totals from the assignment log (180,000 sessions; sample rows above are a balanced preview sample)",
    },
)

# ---------------------------------------------------------------------------
# Dataset 17: Booking.com/Microsoft-style checkout A/B test with pre-experiment
# covariates — CUPED inputs (variant + converted + pre_exp_gmv_30d) on a clean
# balanced 10/10 split (no SRM: negative control for the SRM gate)
# ---------------------------------------------------------------------------
CHECKOUT_CUPED_UPLIFT = _entry(
    "checkout_cuped_uplift",
    EXPERIMENTATION,
    [
        {"session_id": "CU-001", "user_id": "CUU-01", "experiment_id": "EXP-CK2", "variant": "control", "device_type": "mobile", "pre_exp_gmv_30d": 120, "converted": 1, "order_value_usd": 95.50, "checkout_latency_ms": 410},
        {"session_id": "CU-002", "user_id": "CUU-02", "experiment_id": "EXP-CK2", "variant": "control", "device_type": "desktop", "pre_exp_gmv_30d": 90, "converted": 1, "order_value_usd": 88.00, "checkout_latency_ms": 390},
        {"session_id": "CU-003", "user_id": "CUU-03", "experiment_id": "EXP-CK2", "variant": "control", "device_type": "mobile", "pre_exp_gmv_30d": 150, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 470},
        {"session_id": "CU-004", "user_id": "CUU-04", "experiment_id": "EXP-CK2", "variant": "control", "device_type": "desktop", "pre_exp_gmv_30d": 60, "converted": 1, "order_value_usd": 72.50, "checkout_latency_ms": 355},
        {"session_id": "CU-005", "user_id": "CUU-05", "experiment_id": "EXP-CK2", "variant": "control", "device_type": "mobile", "pre_exp_gmv_30d": 40, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 520},
        {"session_id": "CU-006", "user_id": "CUU-06", "experiment_id": "EXP-CK2", "variant": "control", "device_type": "desktop", "pre_exp_gmv_30d": 25, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 610},
        {"session_id": "CU-007", "user_id": "CUU-07", "experiment_id": "EXP-CK2", "variant": "control", "device_type": "mobile", "pre_exp_gmv_30d": 10, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 640},
        {"session_id": "CU-008", "user_id": "CUU-08", "experiment_id": "EXP-CK2", "variant": "control", "device_type": "desktop", "pre_exp_gmv_30d": 80, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 430},
        {"session_id": "CU-009", "user_id": "CUU-09", "experiment_id": "EXP-CK2", "variant": "control", "device_type": "mobile", "pre_exp_gmv_30d": 0, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 705},
        {"session_id": "CU-010", "user_id": "CUU-10", "experiment_id": "EXP-CK2", "variant": "control", "device_type": "desktop", "pre_exp_gmv_30d": 55, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 500},
        {"session_id": "CU-011", "user_id": "CUU-11", "experiment_id": "EXP-CK2", "variant": "treatment", "device_type": "mobile", "pre_exp_gmv_30d": 120, "converted": 1, "order_value_usd": 99.00, "checkout_latency_ms": 395},
        {"session_id": "CU-012", "user_id": "CUU-12", "experiment_id": "EXP-CK2", "variant": "treatment", "device_type": "desktop", "pre_exp_gmv_30d": 90, "converted": 1, "order_value_usd": 91.50, "checkout_latency_ms": 370},
        {"session_id": "CU-013", "user_id": "CUU-13", "experiment_id": "EXP-CK2", "variant": "treatment", "device_type": "mobile", "pre_exp_gmv_30d": 150, "converted": 1, "order_value_usd": 118.00, "checkout_latency_ms": 405},
        {"session_id": "CU-014", "user_id": "CUU-14", "experiment_id": "EXP-CK2", "variant": "treatment", "device_type": "desktop", "pre_exp_gmv_30d": 60, "converted": 1, "order_value_usd": 65.00, "checkout_latency_ms": 340},
        {"session_id": "CU-015", "user_id": "CUU-15", "experiment_id": "EXP-CK2", "variant": "treatment", "device_type": "mobile", "pre_exp_gmv_30d": 40, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 480},
        {"session_id": "CU-016", "user_id": "CUU-16", "experiment_id": "EXP-CK2", "variant": "treatment", "device_type": "desktop", "pre_exp_gmv_30d": 25, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 590},
        {"session_id": "CU-017", "user_id": "CUU-17", "experiment_id": "EXP-CK2", "variant": "treatment", "device_type": "mobile", "pre_exp_gmv_30d": 10, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 655},
        {"session_id": "CU-018", "user_id": "CUU-18", "experiment_id": "EXP-CK2", "variant": "treatment", "device_type": "desktop", "pre_exp_gmv_30d": 80, "converted": 1, "order_value_usd": 74.00, "checkout_latency_ms": 420},
        {"session_id": "CU-019", "user_id": "CUU-19", "experiment_id": "EXP-CK2", "variant": "treatment", "device_type": "mobile", "pre_exp_gmv_30d": 0, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 690},
        {"session_id": "CU-020", "user_id": "CUU-20", "experiment_id": "EXP-CK2", "variant": "treatment", "device_type": "desktop", "pre_exp_gmv_30d": 55, "converted": 0, "order_value_usd": 0.0, "checkout_latency_ms": 530},
    ],
    "CUPED-ready A/B test: variant + converted + pre_exp_gmv_30d on a balanced 10/10 split (no injected flaw)",
    "ECM-FIND-14 computes CUPED theta and variance reduction; ECM-GATE-03 passes (balanced-arm negative control)",
)

# ---------------------------------------------------------------------------
# Dataset 18: GA4-style clickstream with superhuman-velocity scraper sessions
# (400 events in 30 seconds < the absolute 500-event threshold, but 13.3
# events/second > the 5/sec ratio threshold) + an IAB-listed preview bot
# (facebookexternalhit — no 'bot' substring) concentrated in one arm
# ---------------------------------------------------------------------------
GA4_CLICKSTREAM_BOT_VELOCITY = _entry(
    "ga4_clickstream_bot_velocity",
    MERCHANDISING,
    [
        {"session_id": "GA-001", "user_id": "GU-01", "variant": "control", "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/121.0.0.0", "session_events": 22, "session_duration_sec": 410, "page_views": 11, "converted": 1, "order_value_usd": 84.00},
        {"session_id": "GA-002", "user_id": "GU-02", "variant": "control", "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) Safari/604.1", "session_events": 15, "session_duration_sec": 280, "page_views": 8, "converted": 0, "order_value_usd": 0.0},
        {"session_id": "GA-003", "user_id": "GU-03", "variant": "control", "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_3) Safari/17.3", "session_events": 19, "session_duration_sec": 350, "page_views": 10, "converted": 1, "order_value_usd": 112.00},
        {"session_id": "GA-004", "user_id": "GU-04", "variant": "control", "user_agent": "Mozilla/5.0 (Linux; Android 14) Chrome/121.0.0.0", "session_events": 8, "session_duration_sec": 95, "page_views": 5, "converted": 0, "order_value_usd": 0.0},
        {"session_id": "GA-005", "user_id": "GU-05", "variant": "control", "user_agent": "Mozilla/5.0 (X11; Linux x86_64) Firefox/122.0", "session_events": 26, "session_duration_sec": 640, "page_views": 14, "converted": 1, "order_value_usd": 96.50},
        {"session_id": "GA-006", "user_id": "GU-06", "variant": "control", "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Edge/121.0.0.0", "session_events": 12, "session_duration_sec": 210, "page_views": 7, "converted": 0, "order_value_usd": 0.0},
        {"session_id": "GA-007", "user_id": "GU-07", "variant": "control", "user_agent": "Mozilla/5.0 (iPad; CPU OS 17_3 like Mac OS X) Safari/604.1", "session_events": 17, "session_duration_sec": 305, "page_views": 9, "converted": 0, "order_value_usd": 0.0},
        {"session_id": "GA-008", "user_id": "GU-08", "variant": "control", "user_agent": "Mozilla/5.0 (Android 13; SM-G991B) Chrome/121.0.0.0", "session_events": 30, "session_duration_sec": 705, "page_views": 16, "converted": 1, "order_value_usd": 133.20},
        {"session_id": "GA-009", "user_id": "GU-09", "variant": "treatment", "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 16_6 like Mac OS X) Safari/604.1", "session_events": 14, "session_duration_sec": 260, "page_views": 8, "converted": 0, "order_value_usd": 0.0},
        {"session_id": "GA-010", "user_id": "GU-10", "variant": "treatment", "user_agent": "Mozilla/5.0 (Windows NT 11.0; Win64; x64) Firefox/122.0", "session_events": 21, "session_duration_sec": 430, "page_views": 12, "converted": 1, "order_value_usd": 101.00},
        {"session_id": "GA-011", "user_id": "GU-11", "variant": "treatment", "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_6) Chrome/121.0.0.0", "session_events": 9, "session_duration_sec": 150, "page_views": 6, "converted": 0, "order_value_usd": 0.0},
        {"session_id": "GA-012", "user_id": "GU-12", "variant": "treatment", "user_agent": "Mozilla/5.0 (Linux; Android 12) Chrome/120.0.0.0", "session_events": 28, "session_duration_sec": 600, "page_views": 15, "converted": 1, "order_value_usd": 121.00},
        {"session_id": "GA-013", "user_id": "GU-13", "variant": "treatment", "user_agent": "Mozilla/5.0 (Android 14; Pixel 8) Chrome/121.0.0.0", "session_events": 11, "session_duration_sec": 185, "page_views": 6, "converted": 0, "order_value_usd": 0.0},
        {"session_id": "GA-014", "user_id": "GU-14", "variant": "treatment", "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/121.0.0.0", "session_events": 400, "session_duration_sec": 30, "page_views": 110, "converted": 0, "order_value_usd": 0.0},
        {"session_id": "GA-015", "user_id": "GU-15", "variant": "treatment", "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_3) Safari/17.3", "session_events": 420, "session_duration_sec": 25, "page_views": 95, "converted": 0, "order_value_usd": 0.0},
        {"session_id": "GA-016", "user_id": "GU-16", "variant": "treatment", "user_agent": "facebookexternalhit/1.1", "session_events": 60, "session_duration_sec": 45, "page_views": 18, "converted": 0, "order_value_usd": 0.0},
    ],
    "superhuman bot velocity: 400 events in 30 seconds (13.3/sec, below the absolute 500-event cap) + IAB-listed preview bot, all in one arm",
    "ECM-GATE-05 fires on the events/min ratio + expanded UA list; ECM-FIND-01 flags the bot-share arm asymmetry",
)

SWARM_ECOMMERCE_DATASETS: list[dict[str, Any]] = [
    OLIST_BRAZILIAN_ECOMMERCE,
    ONLINE_RETAIL_II_UCI,
    INSTACART_MARKET_BASKET,
    CRITEO_DISPLAY_ADS_CONVERSION,
    TELCO_CUSTOMER_CHURN,
    AB_TEST_CLICKSTREAM_SRM,
    MARKETING_MULTI_TOUCH_ATTRIBUTION,
    BLACK_FRIDAY_PURCHASES,
    AMAZON_PRODUCT_REVIEWS,
    BG_NBD_CUSTOMER_CLV,
    BG_NBD_LINE_ITEM_GRAIN,
    RFM_CUSTOMER_SEGMENTATION,
    CART_ABANDONMENT_FUNNEL,
    COHORT_RETENTION_CURVES,
    RETURNS_AND_REFUNDS_LOG,
    DELIVERY_NPS_CSAT,
    MULTI_ARM_PROMO_SRM,
    CHECKOUT_CUPED_UPLIFT,
    GA4_CLICKSTREAM_BOT_VELOCITY,
]

_BY_NAME: dict[str, dict[str, Any]] = {d["dataset_name"]: d for d in SWARM_ECOMMERCE_DATASETS}


def _orchestrate(dataset_name: str) -> Any:
    ds = _BY_NAME[dataset_name]
    orchestrator = HarnessOrchestrator()
    return orchestrator.orchestrate(
        OrchestrationRequest(
            dataset_name=ds["dataset_name"],
            rows=ds["rows"],
            metadata=ds["metadata"],
        )
    )


@pytest.mark.parametrize("ds", SWARM_ECOMMERCE_DATASETS, ids=lambda d: d["dataset_name"])
def test_routing_affinity_sub_domain_and_payload_invariants(ds: dict[str, Any]) -> None:
    """Every dataset must route to ecommerce, beat all competitor harnesses, and
    detect the exact sub-domain with full payload invariants."""
    harness = EcommerceHarness()
    profile = profile_tabular_data(ds["dataset_name"], ds["rows"], metadata=ds["metadata"])

    # Dataset-quality invariants required by the swarm brief.
    assert 8 <= len(ds["rows"]) <= 20
    n_cols = len({key for row in ds["rows"] for key in row})
    assert 8 <= n_cols <= 14

    # Harness affinity dominance.
    affinity = harness.detect_affinity(profile)
    assert affinity >= 0.70, f"{ds['dataset_name']} ecommerce affinity too low: {affinity}"

    # Exact sub-domain detection.
    sub_domain = harness.detect_sub_domain(profile)
    assert sub_domain == ds["expected_sub_domain"]
    assert sub_domain in ECOMMERCE_SUB_DOMAINS

    # End-to-end orchestrator routing: ecommerce must win across all industries.
    resp = _orchestrate(ds["dataset_name"])
    assert resp.routing_decision.primary_industry == IndustryType.ECOMMERCE
    scores = resp.routing_decision.scores
    assert scores["ecommerce"] == max(scores.values()), (
        f"{ds['dataset_name']} routing scores: {scores}"
    )

    # Compiled payload invariants.
    payload = resp.primary_harness
    assert payload.industry == IndustryType.ECOMMERCE
    assert payload.sub_domain == ds["expected_sub_domain"]
    assert len(payload.what_is_critical) >= 3
    assert len(payload.what_to_ignore) >= 2
    assert len(payload.analysis_angles) >= 6
    assert len(payload.quality_gates) >= 6
    assert len(payload.real_data_findings) >= 2
    assert len(payload.competition_insights) >= 4
    assert len(payload.step_by_step_workflow) >= 5

    gate_results = {g.gate_id: g for g in payload.gate_results}
    assert set(gate_results) >= {
        "ECM-GATE-01",
        "ECM-GATE-02",
        "ECM-GATE-03",
        "ECM-GATE-04",
        "ECM-GATE-05",
        "ECM-GATE-06",
    }

    prompt = payload.system_prompt_directive
    assert "What Is Critical" in prompt
    assert "What To Ignore or Drop" in prompt
    assert "Real-Data Quantitative Diagnostics" in prompt


# ---------------------------------------------------------------------------
# Flaw-detection tests: the harness must actually CATCH the injected trap.
# ---------------------------------------------------------------------------


def test_olist_brazilian_ecommerce_post_checkout_leakage_detection() -> None:
    resp = _orchestrate("olist_brazilian_ecommerce")
    payload = resp.primary_harness

    gates = {g.gate_id: g for g in payload.gate_results}
    assert gates["ECM-GATE-01"].passed is False
    assert gates["ECM-GATE-01"].severity == "blocker"
    assert set(gates["ECM-GATE-01"].affected_columns) == {"refund_flag", "cancellation_status"}

    ignore_matched = {c for fg in payload.what_to_ignore for c in fg.matched_columns}
    assert {"refund_flag", "cancellation_status"} <= ignore_matched

    # Cancelled orders mixed into GMV must also be flagged (warning gate).
    assert gates["ECM-GATE-04"].passed is False
    assert "order_status" in gates["ECM-GATE-04"].affected_columns

    # Olist delivery-delay review cliff must be quantified.
    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-03" in findings
    assert findings["ECM-FIND-03"].metric_value >= 1.0


def test_online_retail_ii_uci_negative_quantity_detection() -> None:
    resp = _orchestrate("online_retail_ii_uci")
    payload = resp.primary_harness

    gates = {g.gate_id: g for g in payload.gate_results}
    assert gates["ECM-GATE-02"].passed is False
    assert gates["ECM-GATE-02"].severity == "blocker"
    assert "Quantity" in gates["ECM-GATE-02"].affected_columns

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-02" in findings
    assert findings["ECM-FIND-02"].severity == "warning"
    assert findings["ECM-FIND-02"].metric_value > 25.0  # ~28% GMV eroded by C-invoices


def test_instacart_market_basket_customer_grouping_detection() -> None:
    resp = _orchestrate("instacart_market_basket")
    payload = resp.primary_harness

    gates = {g.gate_id: g for g in payload.gate_results}
    assert gates["ECM-GATE-06"].passed is True
    assert "user_id" in gates["ECM-GATE-06"].affected_columns
    assert "GroupKFold" in gates["ECM-GATE-06"].details

    # Critical field guidance must mandate GroupKFold on the customer entity key.
    user_fg = next(fg for fg in payload.what_is_critical if "user_id" in fg.matched_columns)
    assert user_fg.criticality.value == "mandatory"
    assert "GroupKFold" in user_fg.handling_instruction
    assert any("Splitting sessions or orders of the same user" in pit for pit in user_fg.pitfalls)

    # Repeat-purchase cadence must be quantified from the multi-order customers.
    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-04" in findings
    assert findings["ECM-FIND-04"].metric_value > 50.0  # 3/4 customers repeat


def test_criteo_display_ads_conversion_zero_inflation_detection() -> None:
    resp = _orchestrate("criteo_display_ads_conversion")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-06" in findings
    imbalance = findings["ECM-FIND-06"]
    assert imbalance.severity == "warning"
    assert imbalance.metric_value == 12.5  # 2 conversions out of 16 impressions
    assert "hurdle" in imbalance.recommended_action


def test_telco_customer_churn_cancel_date_leakage_detection() -> None:
    resp = _orchestrate("telco_customer_churn")
    payload = resp.primary_harness

    gates = {g.gate_id: g for g in payload.gate_results}
    assert gates["ECM-GATE-01"].passed is False
    assert gates["ECM-GATE-01"].severity == "blocker"
    assert set(gates["ECM-GATE-01"].affected_columns) == {"cancel_date"}

    ignore_matched = {c for fg in payload.what_to_ignore for c in fg.matched_columns}
    assert "cancel_date" in ignore_matched


def test_ab_test_clickstream_srm_55_45_and_bot_user_agent_detection() -> None:
    resp = _orchestrate("ab_test_clickstream_srm")
    payload = resp.primary_harness

    # SRM gate must fail: sample rows show the 55/45 split while the metadata
    # carries the full-population Pearson chi-square p-value.
    gates = {g.gate_id: g for g in payload.gate_results}
    assert gates["ECM-GATE-03"].passed is False
    assert gates["ECM-GATE-03"].severity == "blocker"
    assert "variant" in gates["ECM-GATE-03"].affected_columns
    assert "srm_p_value" in gates["ECM-GATE-03"].details

    # Bot/crawler user-agent gate must fail and name the offending columns.
    assert gates["ECM-GATE-05"].passed is False
    assert "user_agent" in gates["ECM-GATE-05"].affected_columns
    assert "session_events" in gates["ECM-GATE-05"].affected_columns

    # The SRM chi-square finding must be elevated to critical via metadata.
    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert findings["ECM-FIND-01"].severity == "critical"
    assert "variant" in findings["ECM-FIND-01"].affected_columns
    assert "srm_p_value" in findings["ECM-FIND-01"].interpretation


def test_marketing_multi_touch_attribution_duplicate_row_detection() -> None:
    resp = _orchestrate("marketing_multi_touch_attribution")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-07" in findings
    dup = findings["ECM-FIND-07"]
    assert dup.severity == "warning"
    assert dup.metric_value >= 1  # TCH-02 double-logged
    assert "order_id" in dup.affected_columns
    assert "Deduplicate" in dup.recommended_action


def test_black_friday_purchases_currency_mix_detection() -> None:
    resp = _orchestrate("black_friday_purchases")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-08" in findings
    currency = findings["ECM-FIND-08"]
    assert currency.severity == "warning"
    assert currency.metric_value == 4  # INR + USD + BRL + EUR
    assert "currency" in currency.affected_columns
    assert "purchase_amount" in currency.affected_columns
    assert "FX" in currency.recommended_action or "reporting currency" in currency.recommended_action


def test_amazon_product_reviews_duplicate_row_detection() -> None:
    resp = _orchestrate("amazon_product_reviews")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-07" in findings
    dup = findings["ECM-FIND-07"]
    assert dup.metric_value >= 1  # R3PD4ZCJ4QXWO double-ingested
    assert "review_id" in dup.affected_columns


def test_bg_nbd_customer_clv_naive_linear_clv_detection() -> None:
    resp = _orchestrate("bg_nbd_customer_clv")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-13" in findings
    naive = findings["ECM-FIND-13"]
    assert naive.severity == "warning"
    assert naive.affected_columns == ["clv_naive_linear_12m"]
    assert "BG/NBD" in naive.recommended_action
    assert "Gamma-Gamma" in naive.recommended_action

    # BG/NBD + Gamma-Gamma guidance must also appear in the compiled prompt
    # (angles/workflow for the CLV retention sub-domain).
    assert "BG/NBD" in payload.system_prompt_directive


def test_rfm_customer_segmentation_pii_detection() -> None:
    resp = _orchestrate("rfm_customer_segmentation")
    payload = resp.primary_harness

    ignore_matched = {c for fg in payload.what_to_ignore for c in fg.matched_columns}
    assert "email_raw" in ignore_matched
    assert "phone_raw" in ignore_matched

    critical_matched = {c for fg in payload.what_is_critical for c in fg.matched_columns}
    assert {"recency_days", "monetary_total_usd", "customer_id"} <= critical_matched


def test_cart_abandonment_funnel_missing_timestamps_detection() -> None:
    resp = _orchestrate("cart_abandonment_funnel")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-12" in findings
    missing_ts = findings["ECM-FIND-12"]
    assert missing_ts.severity == "warning"
    assert missing_ts.metric_value == 0  # temporal_columns_present
    assert "T_0" in missing_ts.interpretation
    assert "session_id" in missing_ts.affected_columns

    # Entity gate still passes with customer_id for GroupKFold.
    gates = {g.gate_id: g for g in payload.gate_results}
    assert gates["ECM-GATE-06"].passed is True
    assert "customer_id" in gates["ECM-GATE-06"].affected_columns


def test_cohort_retention_curves_right_censoring_detection() -> None:
    resp = _orchestrate("cohort_retention_curves")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-09" in findings
    censored = findings["ECM-FIND-09"]
    assert censored.severity == "warning"
    assert censored.metric_value == 4  # 2025-02 .. 2025-05 cohorts censored
    assert "right-censored" in censored.interpretation


def test_returns_and_refunds_log_over_refund_detection() -> None:
    resp = _orchestrate("returns_and_refunds_log")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-11" in findings
    over_refund = findings["ECM-FIND-11"]
    assert over_refund.severity == "warning"
    assert over_refund.metric_value == 2  # RMA-8803 & RMA-8804 exceed order GMV
    assert "refund_claimed_usd" in over_refund.affected_columns
    assert "order_gmv" in over_refund.affected_columns

    # Heavy refund erosion must also be quantified by the GMV bridge.
    assert "ECM-FIND-02" in findings
    assert findings["ECM-FIND-02"].severity == "warning"


def test_delivery_nps_csat_scale_violation_and_cliff_detection() -> None:
    resp = _orchestrate("delivery_nps_csat")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-10" in findings
    violation = findings["ECM-FIND-10"]
    assert violation.severity == "warning"
    assert violation.metric_value >= 1  # nps_score = 11
    assert "nps_score" in violation.affected_columns

    # Late deliveries must still show the CSAT cliff.
    assert "ECM-FIND-03" in findings
    assert findings["ECM-FIND-03"].metric_value >= 1.0


# ---------------------------------------------------------------------------
# Round-3 capability tests (research gap items E1-E5).
# ---------------------------------------------------------------------------


def test_multi_arm_promo_srm_contract_detection() -> None:
    """E2: a 3-arm 55/25/20 split must fire the SRM blocker via the
    arm_counts + expected_allocation metadata contract with an EXACT multi-arm
    chi-square (previously a hard-coded k>2 placeholder)."""
    resp = _orchestrate("multi_arm_promo_srm")
    payload = resp.primary_harness

    gates = {g.gate_id: g for g in payload.gate_results}
    assert gates["ECM-GATE-03"].passed is False
    assert gates["ECM-GATE-03"].severity == "blocker"
    assert "arm_counts" in gates["ECM-GATE-03"].details
    assert "expected_allocation" in gates["ECM-GATE-03"].details
    assert "variant" in gates["ECM-GATE-03"].affected_columns

    findings = {f.finding_id: f for f in payload.real_data_findings}
    srm = findings["ECM-FIND-01"]
    assert srm.severity == "critical"
    # Exact full-population chi-square: (9000^2/90000) + 0 + (9000^2/45000) = 2700.0
    assert srm.metric_value == 2700.0
    assert "arm_counts" in srm.interpretation
    assert "chi2=2700.00" in srm.interpretation
    assert "df=2" in srm.interpretation
    assert "BLOCKER" in srm.recommended_action

    # Negative control: no pre-experiment covariate column -> no CUPED finding.
    assert "ECM-FIND-14" not in findings


def test_srm_metadata_contract_negative_controls() -> None:
    """E2 negative controls: balanced arm totals pass, and a NON-EQUAL expected
    allocation is honored (observed==expected 60/40 -> chi2 == 0)."""
    harness = EcommerceHarness()

    balanced_rows = [
        {"session_id": f"B-{i}", "variant": arm, "converted": i % 2}
        for i, arm in enumerate(["control", "treatment_a", "treatment_b"] * 6)
    ]
    profile = profile_tabular_data(
        "multi_arm_balanced_contract",
        balanced_rows,
        metadata={"arm_counts": {"control": 60000, "treatment_a": 60000, "treatment_b": 60000}},
    )
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=balanced_rows)}
    assert gates["ECM-GATE-03"].passed is True
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=balanced_rows)}
    assert findings["ECM-FIND-01"].severity == "insight"
    assert findings["ECM-FIND-01"].metric_value == 0.0  # exact chi-square == 0 on equal totals

    # Observed matches a non-equal 60/40 expected allocation -> no SRM.
    rows_6040 = [
        {"session_id": f"N-{i}", "variant": "control" if i % 5 < 3 else "treatment", "converted": i % 2}
        for i in range(20)
    ]
    profile_6040 = profile_tabular_data(
        "nonequal_expected_allocation_ok",
        rows_6040,
        metadata={
            "arm_counts": {"control": 60000, "treatment": 40000},
            "expected_allocation": {"control": 0.6, "treatment": 0.4},
        },
    )
    gates_6040 = {g.gate_id: g for g in harness.evaluate_quality_gates(profile_6040, sample_rows=rows_6040)}
    assert gates_6040["ECM-GATE-03"].passed is True

    # Observed 50/50 vs the same 60/40 expectation -> chi2 = 1666.67 + 2500 -> SRM fires.
    rows_mismatch = [
        {"session_id": f"M-{i}", "variant": "control" if i < 10 else "treatment", "converted": i % 2}
        for i in range(20)
    ]
    profile_mismatch = profile_tabular_data(
        "nonequal_expected_allocation_mismatch",
        rows_mismatch,
        metadata={
            "arm_counts": {"control": 50000, "treatment": 50000},
            "expected_allocation": {"control": 0.6, "treatment": 0.4},
        },
    )
    gates_mismatch = {g.gate_id: g for g in harness.evaluate_quality_gates(profile_mismatch, sample_rows=rows_mismatch)}
    assert gates_mismatch["ECM-GATE-03"].passed is False
    findings_mismatch = {
        f.finding_id: f for f in harness.compute_real_data_findings(profile_mismatch, sample_rows=rows_mismatch)
    }
    assert findings_mismatch["ECM-FIND-01"].severity == "critical"
    assert abs(findings_mismatch["ECM-FIND-01"].metric_value - 4166.6667) < 0.01


def test_chi2_sf_exactness_and_multi_arm_row_level_srm() -> None:
    """E2: the pure-Python chi-square survival function must match closed forms,
    and a 3-arm sample-row imbalance must get an EXACT p-value (the old code
    returned a hard-coded 0.0001/0.5 placeholder for k > 2)."""
    # df=1: sf(x) == erfc(sqrt(x/2))  (identical to the legacy 2-arm formula).
    for x in (0.5, 3.841458820694124, 12.8, 42.0):
        assert abs(_chi2_sf(x, 1) - math.erfc(math.sqrt(x / 2.0))) < 1e-12
    # df=2: sf(x) == exp(-x/2).
    assert abs(_chi2_sf(2.0, 2) - math.exp(-1.0)) < 1e-12
    # df=4: sf(x) == exp(-x/2) * (1 + x/2).
    assert abs(_chi2_sf(7.0, 4) - math.exp(-3.5) * 4.5) < 1e-12
    # Boundaries.
    assert _chi2_sf(0.0, 2) == 1.0
    assert _chi2_sf(-3.0, 5) == 1.0
    assert _chi2_sf(2700.0, 2) < 1e-100  # the multi-arm SRM fixture magnitude

    # Direct contract helper: 55/25/20 vs equal thirds on 180k sessions.
    fit = _compute_srm_chi2({"control": 99000, "treatment_a": 45000, "treatment_b": 36000}, None)
    assert fit is not None
    chi2, p_val, expected, ratios = fit
    assert abs(chi2 - 38700.0) < 1.0  # N * sum((share-1/3)^2 / (1/3)) for 55/25/20
    assert p_val < 1e-100
    assert abs(ratios["control"] - 1.0 / 3.0) < 1e-9

    # Row-level 3-arm SRM WITHOUT metadata: 15/3/2 -> chi2 ~= 15.7, p ~= 3.9e-4 (< 0.001).
    harness = EcommerceHarness()
    imbalanced_rows = [
        {"session_id": f"R-{i}", "variant": arm, "converted": i % 2}
        for i, arm in enumerate(["arm_a"] * 15 + ["arm_b"] * 3 + ["arm_c"] * 2)
    ]
    profile = profile_tabular_data("three_arm_imbalanced_rows_only", imbalanced_rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=imbalanced_rows)}
    assert gates["ECM-GATE-03"].passed is False  # minority arm share 10% + exact p < 0.001
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=imbalanced_rows)}
    srm = findings["ECM-FIND-01"]
    assert srm.severity == "critical"
    assert abs(srm.metric_value - 15.7) < 0.01
    match = re.search(r"exact p_value=([0-9.eE+-]+)", srm.interpretation)
    assert match is not None
    p_parsed = float(match.group(1))
    assert 1e-5 < p_parsed < 0.001  # EXACT p-value, not the legacy 0.0001/0.5 placeholder
    assert p_parsed not in (0.0001, 0.5)

    # Negative control: balanced 3-arm rows -> exact p == 1.0, insight severity.
    balanced_rows = [
        {"session_id": f"RB-{i}", "variant": arm, "converted": i % 2}
        for i, arm in enumerate(["arm_a", "arm_b", "arm_c"] * 6)
    ]
    profile_bal = profile_tabular_data("three_arm_balanced_rows_only", balanced_rows)
    gates_bal = {g.gate_id: g for g in harness.evaluate_quality_gates(profile_bal, sample_rows=balanced_rows)}
    assert gates_bal["ECM-GATE-03"].passed is True
    findings_bal = {f.finding_id: f for f in harness.compute_real_data_findings(profile_bal, sample_rows=balanced_rows)}
    assert findings_bal["ECM-FIND-01"].severity == "insight"
    assert findings_bal["ECM-FIND-01"].metric_value == 0.0


def test_checkout_cuped_variance_reduction_computed() -> None:
    """E1: variant + outcome + pre-experiment covariate coexist -> CUPED theta
    and variance-reduction % are COMPUTED (ECM-FIND-14), on a clean balanced
    split (SRM gate negative control)."""
    resp = _orchestrate("checkout_cuped_uplift")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-14" in findings
    cuped = findings["ECM-FIND-14"]
    assert cuped.metric_name == "cuped_variance_reduction_pct"
    assert 25.0 <= cuped.metric_value <= 60.0  # designed corr(converted, pre_exp_gmv) ~= 0.60
    assert cuped.severity == "insight"
    assert "theta=Cov(Y,X_pre)/Var(X_pre)" in cuped.interpretation
    assert "pre_exp_gmv_30d" in cuped.interpretation
    assert "converted" in cuped.interpretation
    assert "1 - rho^2" in cuped.interpretation
    assert cuped.affected_columns == ["pre_exp_gmv_30d", "converted"]
    assert "CUPED-adjusted" in cuped.interpretation
    assert "effective traffic multiplier" in cuped.recommended_action

    # Balanced 10/10 arms: no SRM (negative control for Gate-3 / FIND-01).
    gates = {g.gate_id: g for g in payload.gate_results}
    assert gates["ECM-GATE-03"].passed is True
    assert findings["ECM-FIND-01"].severity == "insight"

    # No frequency/recency/T triplet -> no BG/NBD finding; no bots -> Gate-5 passes.
    assert "ECM-FIND-15" not in findings
    assert gates["ECM-GATE-05"].passed is True


def test_ab_test_srm_cuped_and_bot_asymmetry_fire_together() -> None:
    """E1 + E4 on the SRM fixture: CUPED computes variance reduction from the
    pre_exp_gmv_30d covariate, and the 3 crawler sessions concentrated in the
    treatment arm are flagged as the SRM root cause."""
    resp = _orchestrate("ab_test_clickstream_srm")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    # CUPED: covariate + binary outcome coexist with the variant column.
    assert "ECM-FIND-14" in findings
    cuped = findings["ECM-FIND-14"]
    assert cuped.metric_name == "cuped_variance_reduction_pct"
    assert cuped.metric_value > 30.0  # converted <-> pre_exp_gmv_30d are strongly correlated
    assert "pre_exp_gmv_30d" in cuped.affected_columns

    # Bot asymmetry feeds the SRM diagnosis (all 3 crawlers sit in 'treatment').
    srm = findings["ECM-FIND-01"]
    assert "Bot-asymmetry diagnostic" in srm.interpretation
    assert "3 of them in arm 'treatment'" in srm.interpretation
    assert "root cause" in srm.interpretation


def test_bg_nbd_probabilistic_clv_p_alive_and_naive_delta() -> None:
    """E3: BG/NBD + Gamma-Gamma are really FIT on (frequency, recency, T);
    P(alive), expected transactions, DERT are computed and the naive linear CLV
    column is quantified as an overstatement (Jasek et al. ~130%)."""
    resp = _orchestrate("bg_nbd_customer_clv")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-15" in findings
    bgnbd = findings["ECM-FIND-15"]
    assert bgnbd.severity == "warning"
    assert bgnbd.metric_name == "naive_clv_overstatement_pct"
    assert bgnbd.metric_value >= 50.0  # naive mean ~$2.9k vs probabilistic ~$1.0k
    interp = bgnbd.interpretation
    assert "Fitted BG/NBD" in interp
    assert "r=" in interp and "alpha=" in interp and "a=" in interp and "b=" in interp
    assert "Mean P(alive)" in interp
    assert "DERT" in interp
    assert "expected transactions" in interp
    assert "Gamma-Gamma spend fit" in interp
    # Gamma-Gamma independence check: Corr(frequency, monetary) ~ 0.97 -> flagged violated.
    assert "independence" in interp
    assert "violated" in interp
    assert "OVERSTATES" in interp
    for col in ("purchase_frequency_12m", "recency_days", "T_observation_days", "clv_naive_linear_12m"):
        assert col in bgnbd.affected_columns

    # The pre-existing naive-CLV guidance finding must still fire.
    assert "ECM-FIND-13" in findings
    assert findings["ECM-FIND-13"].affected_columns == ["clv_naive_linear_12m"]


def test_bg_nbd_negative_control_missing_observation_window() -> None:
    """E3 negative control: recency + frequency WITHOUT a T observation column
    (rfm_customer_segmentation) must NOT fire the BG/NBD finding."""
    resp = _orchestrate("rfm_customer_segmentation")
    payload = resp.primary_harness
    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-15" not in findings


def test_ga4_bot_velocity_ratio_and_arm_asymmetry() -> None:
    """E4: a 400-events-in-30-seconds session (13.3 events/sec, BELOW the
    absolute 500-event cap) must be caught by the events-per-minute ratio, the
    IAB-listed facebookexternalhit preview bot must be caught by the expanded
    UA list, and the bot concentration in one arm feeds the SRM diagnosis
    WITHOUT falsely declaring an SRM (balanced 8/8 arms)."""
    resp = _orchestrate("ga4_clickstream_bot_velocity")
    payload = resp.primary_harness

    gates = {g.gate_id: g for g in payload.gate_results}
    assert gates["ECM-GATE-05"].passed is False
    assert {"user_agent", "session_events", "session_duration_sec"} <= set(gates["ECM-GATE-05"].affected_columns)
    assert "events/min" in gates["ECM-GATE-05"].details
    assert "superhuman session velocity" in gates["ECM-GATE-05"].details

    findings = {f.finding_id: f for f in payload.real_data_findings}
    srm = findings["ECM-FIND-01"]
    # Balanced 8/8 arms -> NO sample-ratio mismatch (negative control)...
    assert gates["ECM-GATE-03"].passed is True
    assert srm.severity == "insight"
    # ...but the bot asymmetry diagnosis must fire on the variant dimension.
    assert "Bot-asymmetry diagnostic" in srm.interpretation
    assert "3 of them in arm 'treatment'" in srm.interpretation
    assert "purge bot" in srm.interpretation


def test_e5_guardrail_peeking_and_attribution_guidance() -> None:
    """E5: guardrail-comparison, peeking/mSPRT, and attribution-incrementality
    (IAB evidence hierarchy) guidance must reach the compiled payload text."""
    resp = _orchestrate("multi_arm_promo_srm")
    payload = resp.primary_harness
    prompt = payload.system_prompt_directive

    assert "peeking" in prompt
    assert "mSPRT" in prompt
    assert "guardrail" in prompt.lower()
    assert "incrementality" in prompt
    assert "IAB evidence hierarchy" in prompt
    assert "holdouts" in prompt

    # The experimentation angle prescribes guardrail arm-comparison checks.
    ang6 = next(a for a in payload.analysis_angles if a.angle_id == "ECM-ANG-06")
    assert any("guardrail" in check.lower() for check in ang6.statistical_or_domain_checks)
    assert any("mSPRT" in check for check in ang6.statistical_or_domain_checks)
    assert any("IAB evidence hierarchy" in check for check in ang6.statistical_or_domain_checks)

    # The playbook invariants carry the same mandates.
    invariants = ECOMMERCE_PLAYBOOKS["experimentation_ab_testing_and_promotions"]["regulatory_invariants"]
    joined = " ".join(invariants)
    assert "mSPRT" in joined
    assert "Guardrail metrics" in joined
    assert "incrementality" in joined
    workflow = ECOMMERCE_PLAYBOOKS["experimentation_ab_testing_and_promotions"]["workflow"]
    assert any("mSPRT" in step for step in workflow)


# ---------------------------------------------------------------------------
# Round-5 REAL-DATA fix tests: every fix below corresponds to a miss recorded
# in benchmark/real_data/ecommerce_validation.json on the four full-size public
# datasets (Sample Superstore, IBM Telco Churn, Olist orders, UCI Online Retail).
# ---------------------------------------------------------------------------

# Superstore-shaped fixture: multi-line orders (duplicate Order IDs), negative
# Profit return rows, and a Sales column that used to match no monetary token.
_SUPERSTORE_LIKE_ROWS: list[dict[str, Any]] = [
    {"Row ID": 1, "Order ID": "CA-2016-001", "Order Date": "11-08-2016", "Ship Date": "11-11-2016", "Ship Mode": "Second Class", "Customer ID": "CG-12520", "Segment": "Consumer", "Country": "United States", "Category": "Furniture", "Product Name": "Bush Somerset Bookcase", "Sales": 261.96, "Quantity": 2, "Discount": 0.0, "Profit": 41.91},
    {"Row ID": 2, "Order ID": "CA-2016-001", "Order Date": "11-08-2016", "Ship Date": "11-11-2016", "Ship Mode": "Second Class", "Customer ID": "CG-12520", "Segment": "Consumer", "Country": "United States", "Category": "Furniture", "Product Name": "Hon Deluxe Chair", "Sales": 731.94, "Quantity": 3, "Discount": 0.0, "Profit": 219.58},
    {"Row ID": 3, "Order ID": "CA-2016-001", "Order Date": "11-08-2016", "Ship Date": "11-11-2016", "Ship Mode": "Second Class", "Customer ID": "CG-12520", "Segment": "Consumer", "Country": "United States", "Category": "Furniture", "Product Name": "Deluxe Stack Chair", "Sales": 14.62, "Quantity": 2, "Discount": 0.8, "Profit": -6.10},
    {"Row ID": 4, "Order ID": "CA-2016-002", "Order Date": "11-09-2016", "Ship Date": "11-12-2016", "Ship Mode": "Standard Class", "Customer ID": "CG-17850", "Segment": "Corporate", "Country": "United States", "Category": "Office Supplies", "Product Name": "Stapler", "Sales": 95.70, "Quantity": 2, "Discount": 0.2, "Profit": 15.31},
    {"Row ID": 5, "Order ID": "CA-2016-002", "Order Date": "11-09-2016", "Ship Date": "11-12-2016", "Ship Mode": "Standard Class", "Customer ID": "CG-17850", "Segment": "Corporate", "Country": "United States", "Category": "Office Supplies", "Product Name": "Cubify Cube", "Sales": 200.00, "Quantity": 2, "Discount": 0.8, "Profit": -150.00},
    {"Row ID": 6, "Order ID": "CA-2016-003", "Order Date": "11-10-2016", "Ship Date": "11-13-2016", "Ship Mode": "First Class", "Customer ID": "CG-12520", "Segment": "Consumer", "Country": "United States", "Category": "Technology", "Product Name": "Samsung Convoy", "Sales": 50.00, "Quantity": 1, "Discount": 0.0, "Profit": 10.00},
]


def test_superstore_negative_profit_now_visible_to_gate_and_gmv_bridge() -> None:
    """Round-5 fix 1: `Profit`/`Sales` are monetary tokens. The 1,871-negative-Profit
    quirk of the real Sample Superstore previously produced ZERO gate failures; now
    ECM-GATE-02 fails on negative Profit and ECM-FIND-02 counts the refund-like
    loss-making rows as GMV erosion."""
    harness = EcommerceHarness()
    profile = profile_tabular_data("sample_superstore_orders", _SUPERSTORE_LIKE_ROWS)

    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=_SUPERSTORE_LIKE_ROWS)}
    assert gates["ECM-GATE-02"].passed is False
    assert gates["ECM-GATE-02"].severity == "blocker"
    assert "Profit" in gates["ECM-GATE-02"].affected_columns
    assert "Profit" in gates["ECM-GATE-02"].details  # min=-150.0 cited
    # `Sales` is recognized as monetary too, but holds no negative values here.
    assert "Sales" not in gates["ECM-GATE-02"].affected_columns

    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=_SUPERSTORE_LIKE_ROWS)}
    erosion = findings["ECM-FIND-02"]
    # Gross GMV = 1,354.22 over `Sales`; the two negative-Profit rows erode 214.62 (15.85%).
    assert "Sales" in erosion.affected_columns
    assert "Profit" in erosion.affected_columns
    assert pytest.approx(erosion.metric_value, abs=0.05) == 15.85
    assert erosion.severity == "warning"  # >= 15% erosion from refund-like rows
    assert "refund-like loss-making line item" in erosion.interpretation
    assert "Profit" in erosion.interpretation


def test_superstore_repeat_rate_recomputed_on_unique_order_keys() -> None:
    """Round-5 fix 3: the real Superstore's 99.37% 'repeat rate' came from counting
    line items per customer. AOV and the repeat rate are now computed on unique
    order/customer keys, and BOTH grains are reported explicitly."""
    harness = EcommerceHarness()
    profile = profile_tabular_data("sample_superstore_orders", _SUPERSTORE_LIKE_ROWS)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=_SUPERSTORE_LIKE_ROWS)}

    rfm = findings["ECM-FIND-04"]
    # AOV per UNIQUE order key: 1,354.22 Gross GMV / 3 distinct Order IDs = 451.41.
    assert pytest.approx(rfm.metric_value, abs=0.01) == 451.41
    assert "6 line items rolling up to 3 unique order/session keys" in rfm.interpretation
    assert "3 line items share duplicate order keys" in rfm.interpretation
    # Repeat rate on unique order keys: only CG-12520 (2 distinct orders) repeats -> 50%,
    # vs 100% when line items are conflated with repeat purchases.
    assert "Repeat Customer Rate=50.0% on unique order keys" in rfm.interpretation
    assert "(vs 100.0%" in rfm.interpretation
    assert "Order ID" in rfm.affected_columns


def test_unavailable_order_status_now_fails_gate_04() -> None:
    """Round-5 fix 2: Olist's `unavailable` status (609 never-shipped orders on the
    real dataset) previously passed ECM-GATE-04; now it joins the invalid set."""
    rows = [
        {"order_id": "O-1", "customer_id": "C-1", "order_status": "delivered", "order_purchase_timestamp": "2025-01-01 10:00:00", "order_delivered_customer_date": "2025-01-05 14:00:00", "order_estimated_delivery_date": "2025-01-08 00:00:00", "payment_value": 120.00},
        {"order_id": "O-2", "customer_id": "C-2", "order_status": "delivered", "order_purchase_timestamp": "2025-01-02 10:00:00", "order_delivered_customer_date": "2025-01-06 14:00:00", "order_estimated_delivery_date": "2025-01-09 00:00:00", "payment_value": 80.00},
        {"order_id": "O-3", "customer_id": "C-3", "order_status": "unavailable", "order_purchase_timestamp": "2025-01-03 10:00:00", "order_delivered_customer_date": None, "order_estimated_delivery_date": "2025-01-10 00:00:00", "payment_value": 90.00},
        {"order_id": "O-4", "customer_id": "C-4", "order_status": "canceled", "order_purchase_timestamp": "2025-01-04 10:00:00", "order_delivered_customer_date": None, "order_estimated_delivery_date": "2025-01-11 00:00:00", "payment_value": 50.00},
        {"order_id": "O-5", "customer_id": "C-5", "order_status": "delivered", "order_purchase_timestamp": "2025-01-05 10:00:00", "order_delivered_customer_date": "2025-01-09 14:00:00", "order_estimated_delivery_date": "2025-01-12 00:00:00", "payment_value": 60.00},
        {"order_id": "O-6", "customer_id": "C-6", "order_status": "delivered", "order_purchase_timestamp": "2025-01-06 10:00:00", "order_delivered_customer_date": "2025-01-10 14:00:00", "order_estimated_delivery_date": "2025-01-13 00:00:00", "payment_value": 40.00},
    ]
    harness = EcommerceHarness()
    profile = profile_tabular_data("olist_orders_dataset", rows)

    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}
    assert gates["ECM-GATE-04"].passed is False
    assert "order_status" in gates["ECM-GATE-04"].affected_columns
    assert "unavailable" in gates["ECM-GATE-04"].details
    assert "canceled" in gates["ECM-GATE-04"].details

    # The unavailable + canceled rows erode the GMV bridge (140/440 = 31.82%).
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}
    assert pytest.approx(findings["ECM-FIND-02"].metric_value, abs=0.05) == 31.82
    assert findings["ECM-FIND-02"].severity == "warning"


def test_missing_delivered_date_vs_order_status_finding() -> None:
    """Round-5 fix 2b: Olist's 2,965 missing `order_delivered_customer_date` values
    (2.98%, below the 20% missingness threshold) were silently skipped by the SLA
    finding; ECM-FIND-16 now reports the gap with a per-status breakdown and flags
    delivered-without-date integrity contradictions."""
    rows = [
        {"order_id": "O-1", "customer_id": "C-1", "order_status": "delivered", "order_purchase_timestamp": "2025-01-01 10:00:00", "order_delivered_customer_date": "2025-01-05 14:00:00", "order_estimated_delivery_date": "2025-01-08 00:00:00"},
        {"order_id": "O-2", "customer_id": "C-2", "order_status": "delivered", "order_purchase_timestamp": "2025-01-02 10:00:00", "order_delivered_customer_date": "2025-01-06 14:00:00", "order_estimated_delivery_date": "2025-01-09 00:00:00"},
        {"order_id": "O-3", "customer_id": "C-3", "order_status": "canceled", "order_purchase_timestamp": "2025-01-03 10:00:00", "order_delivered_customer_date": None, "order_estimated_delivery_date": "2025-01-10 00:00:00"},
        {"order_id": "O-4", "customer_id": "C-4", "order_status": "unavailable", "order_purchase_timestamp": "2025-01-04 10:00:00", "order_delivered_customer_date": None, "order_estimated_delivery_date": "2025-01-11 00:00:00"},
        {"order_id": "O-5", "customer_id": "C-5", "order_status": "shipped", "order_purchase_timestamp": "2025-01-05 10:00:00", "order_delivered_customer_date": None, "order_estimated_delivery_date": "2025-01-12 00:00:00"},
        {"order_id": "O-6", "customer_id": "C-6", "order_status": "delivered", "order_purchase_timestamp": "2025-01-06 10:00:00", "order_delivered_customer_date": None, "order_estimated_delivery_date": "2025-01-13 00:00:00"},  # delivered WITHOUT a date!
    ]
    harness = EcommerceHarness()
    profile = profile_tabular_data("olist_orders_dataset", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}

    gap = findings["ECM-FIND-16"]
    assert gap.severity == "warning"  # 1 delivered-status row lacks a delivery date
    assert gap.metric_value == 4  # 4 of 6 rows lack the delivery date
    assert "4/6 rows" in gap.interpretation
    assert "canceled" in gap.interpretation and "unavailable" in gap.interpretation
    assert "data-integrity contradiction" in gap.interpretation
    assert "order_delivered_customer_date" in gap.affected_columns
    assert "order_status" in gap.affected_columns

    # Negative control: no missing delivery dates -> no finding.
    complete_rows = [dict(r, order_delivered_customer_date="2025-01-15 00:00:00") for r in rows]
    profile_complete = profile_tabular_data("olist_orders_dataset", complete_rows)
    findings_complete = {
        f.finding_id: f for f in harness.compute_real_data_findings(profile_complete, sample_rows=complete_rows)
    }
    assert "ECM-FIND-16" not in findings_complete


def test_vacuous_rfm_and_funnel_findings_suppressed_without_measures() -> None:
    """Round-5 fix 4: on telco churn (no monetary/order columns) the RFM finding
    emitted AOV=0.0 and the funnel finding counted 7,043 customers as sessions.
    Both must now emit NOTHING when their measure columns are absent; the payload
    still carries the honest SOTA statistical findings."""
    harness = EcommerceHarness()
    rows = TELCO_CUSTOMER_CHURN["rows"]
    profile = profile_tabular_data("telco_customer_churn", rows, metadata=TELCO_CUSTOMER_CHURN["metadata"])

    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}
    assert "ECM-FIND-04" not in findings  # previously AOV=0.0 / repeat=0.0 vacuous
    assert "ECM-FIND-05" not in findings  # previously profiled_session_rows=7043 vacuous

    payload = harness.build_harness_payload(profile, sample_rows=rows)
    finding_ids = {f.finding_id for f in payload.real_data_findings}
    assert "ECM-FIND-04" not in finding_ids
    assert "ECM-FIND-05" not in finding_ids
    # Honest universal SOTA diagnostics still fire on the same rows.
    assert "sota_stat_collinearity_and_target_leakage" in finding_ids
    assert len(payload.real_data_findings) >= 2


def test_mandatory_field_missingness_reported_below_core_threshold() -> None:
    """Round-5 fix 5: telco's 11 blank TotalCharges (0.16%) sat far below the CORE
    20% missingness threshold. ECM-FIND-17 now reports gaps in mandatory commerce
    fields (customer/order keys, monetary columns incl. `*Charges`, status,
    purchase timestamps) at ANY ratio — info-level below 20%."""
    rows = [
        {
            "customerID": f"7590-VHV{i:02d}",
            "tenure": i * 6,
            "MonthlyCharges": 25.0 + i,
            "TotalCharges": (25.0 + i) * i * 6 if i != 4 else None,
            "Churn": "No",
        }
        for i in range(1, 11)
    ]
    harness = EcommerceHarness()
    profile = profile_tabular_data("telco_customer_churn", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}

    assert "ECM-FIND-17" in findings
    scan = findings["ECM-FIND-17"]
    assert scan.severity == "info"  # 1/10 = 10% < 20% -> info-level
    gaps = scan.metric_value["gaps"]
    total_charges_gap = next(g for g in gaps if g["column"] == "TotalCharges")
    assert total_charges_gap["missing_rows"] == 1
    assert "TotalCharges" in scan.interpretation
    assert "TotalCharges" in scan.affected_columns

    # Negative control: a fully populated superstore-like table fires no scan.
    ss_profile = profile_tabular_data("sample_superstore_orders", _SUPERSTORE_LIKE_ROWS)
    ss_findings = {
        f.finding_id: f for f in harness.compute_real_data_findings(ss_profile, sample_rows=_SUPERSTORE_LIKE_ROWS)
    }
    assert "ECM-FIND-17" not in ss_findings


# ---------------------------------------------------------------------------
# Round-7 tests: SRM/experiment upgrades (P1.9, lane 10 findings F1-F9) +
# BG/NBD hardening + stockout censoring wording (P3).
# ---------------------------------------------------------------------------


def test_row_share_srm_is_advisory_low_confidence_without_arm_counts() -> None:
    """R7/P1.9 (L10 F5): with no arm_counts/srm_p_value metadata, the row-level
    SRM screen still fires (10 control vs 1 treatment) but must be labeled
    ADVISORY / LOW CONFIDENCE — rows are not randomization units (heavy users
    mislead) — and point to the arm_counts metadata path."""
    harness = EcommerceHarness()
    rows = [
        {"session_id": f"ADV-{i}", "variant": "control" if i < 10 else "treatment", "converted": i % 2}
        for i in range(11)
    ]
    profile = profile_tabular_data("row_share_advisory_srm", rows)

    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}
    assert gates["ECM-GATE-03"].passed is False
    details = gates["ECM-GATE-03"].details
    # The invented row-share shortcut is now labeled for what it is.
    assert "row-share skew heuristic" in details
    assert "ADVISORY / LOW CONFIDENCE" in details
    assert "rows are not randomization units" in details
    assert "heavy users" in details
    assert "arm_counts" in details

    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}
    srm = findings["ECM-FIND-01"]
    assert srm.severity == "critical"
    assert "ADVISORY / LOW CONFIDENCE" in srm.interpretation
    assert "rows are not randomization units" in srm.interpretation
    # Root-cause taxonomy block must accompany the SRM verdict, with a severity
    # bucket (10/1 vs expected 5.5/5.5 -> worst-arm deviation ~82% -> severe).
    assert "severity bucket: severe" in srm.interpretation
    assert "25 root causes" in srm.interpretation
    for stage in ("assignment", "execution", "log-processing", "triggering"):
        assert stage in srm.interpretation
    assert "treatment effect" in srm.interpretation
    assert "A/A" in srm.interpretation


def test_srm_root_cause_taxonomy_block_on_full_population_srm() -> None:
    """R7/P1.9 (L10 F1/F2): the metadata-driven SRM finding (multi-arm contract)
    carries the full taxonomy block: 25 causes across the four stages, the
    telemetry/latency treatment-effect note, and the A/A instrumentation check."""
    resp = _orchestrate("multi_arm_promo_srm")
    payload = resp.primary_harness

    findings = {f.finding_id: f for f in payload.real_data_findings}
    srm = findings["ECM-FIND-01"]
    assert srm.severity == "critical"
    assert "severity bucket: moderate" in srm.interpretation  # worst arm 20% under expected
    assert "Fabijan" in srm.interpretation
    assert "25 root causes" in srm.interpretation
    for stage in ("assignment", "execution", "log-processing", "triggering"):
        assert stage in srm.interpretation
    assert "can itself be a treatment effect" in srm.interpretation
    assert "telemetry/latency" in srm.interpretation
    assert "A/A" in srm.interpretation
    # No row-only advisory label when full-population metadata exists.
    assert "ADVISORY / LOW CONFIDENCE" not in srm.interpretation


def test_srm_p_threshold_is_a_documented_parameter() -> None:
    """R7/P1.9 (L10 F5): the SRM threshold is a documented, metadata-overridable
    parameter. A mild 26/10 imbalance (exact chi-square p ~= 0.0077) passes the
    0.001 default but fires under a 0.01 override (Statsig warns below 0.01 for
    severity). The gate definition documents the parameter and the Statsig note."""
    harness = EcommerceHarness()
    rows = [
        {"session_id": f"TH-{i}", "variant": "control" if i < 26 else "treatment", "converted": i % 2}
        for i in range(36)
    ]

    profile_default = profile_tabular_data("srm_threshold_default", rows)
    gates_default = {g.gate_id: g for g in harness.evaluate_quality_gates(profile_default, sample_rows=rows)}
    assert gates_default["ECM-GATE-03"].passed is True  # p ~= 0.0077 > 0.001 default
    findings_default = {
        f.finding_id: f for f in harness.compute_real_data_findings(profile_default, sample_rows=rows)
    }
    assert findings_default["ECM-FIND-01"].severity == "insight"

    profile_strict = profile_tabular_data("srm_threshold_override", rows, metadata={"srm_p_threshold": 0.01})
    gates_strict = {g.gate_id: g for g in harness.evaluate_quality_gates(profile_strict, sample_rows=rows)}
    assert gates_strict["ECM-GATE-03"].passed is False  # 0.0077 < 0.01 override
    assert "srm_p_threshold 0.01" in gates_strict["ECM-GATE-03"].details
    findings_strict = {
        f.finding_id: f for f in harness.compute_real_data_findings(profile_strict, sample_rows=rows)
    }
    assert findings_strict["ECM-FIND-01"].severity == "critical"

    # The gate definition documents the parameter, its default, and the Statsig note.
    gate3 = next(g for g in ECOMMERCE_QUALITY_GATES if g.gate_id == "ECM-GATE-03")
    assert "srm_p_threshold" in gate3.validation_logic
    assert "default 0.001" in gate3.validation_logic
    assert "0.01" in gate3.validation_logic  # Statsig severity threshold
    assert "ADVISORY / LOW CONFIDENCE" in gate3.validation_logic  # row-share path labeled


def test_bot_remediation_requires_pre_exposure_only_filtering() -> None:
    """R7/P1.9 (L10 F3): ECM-GATE-05 remediation must filter ONLY by pre-exposure
    signals (user-agent/IP at first exposure) and forbid dropping by
    in-experiment engagement — behaviour-based bot filtering caused the MSN
    carousel SRM and flipped the ship decision; per-arm bot-rate comparison
    mandated (Booking.com). The runtime gate details and the bot-asymmetry
    diagnosis text must stay consistent with the remediation."""
    gate5 = next(g for g in ECOMMERCE_QUALITY_GATES if g.gate_id == "ECM-GATE-05")
    rem = gate5.remediation
    assert "pre-exposure" in rem
    assert "user-agent/IP at first exposure" in rem
    assert "NEVER drop sessions by" in rem
    assert "in-experiment engagement" in rem
    assert "MSN carousel SRM" in rem
    assert "flipped the ship decision" in rem
    assert "per-arm bot rates" in rem
    assert "Booking.com" in rem

    # Runtime gate details + bot-asymmetry diagnosis stay consistent.
    resp = _orchestrate("ga4_clickstream_bot_velocity")
    payload = resp.primary_harness
    gates = {g.gate_id: g for g in payload.gate_results}
    assert gates["ECM-GATE-05"].passed is False
    assert "filter ONLY by pre-exposure signals" in gates["ECM-GATE-05"].details
    assert "NEVER drop sessions by in-experiment engagement" in gates["ECM-GATE-05"].details

    findings = {f.finding_id: f for f in payload.real_data_findings}
    srm = findings["ECM-FIND-01"]
    assert "Bot-asymmetry diagnostic" in srm.interpretation
    assert "purge bot sessions using ONLY pre-exposure signals" in srm.interpretation
    assert "NEVER drop sessions by in-experiment engagement" in srm.interpretation
    assert "Booking.com fixes bot status at first exposure" in srm.interpretation
    assert "compare per-arm bot rates" in srm.interpretation


def test_missing_experiment_checks_aa_novelty_cuped_peeking_text() -> None:
    """R7/P1.9 (L10 F6-F9): A/A-test guidance, novelty/primacy + trigger-day
    (LinkedIn four-bias taxonomy), the CUPED pre-exposure covariate requirement,
    and the classic 26.1% peeking false-positive example must reach the
    playbook invariants, workflow, angle checks, and the compiled prompt."""
    playbook = ECOMMERCE_PLAYBOOKS["experimentation_ab_testing_and_promotions"]
    joined = " ".join(playbook["regulatory_invariants"]) + " " + " ".join(playbook["workflow"])

    # A/A test recommendation.
    assert "A/A test" in joined
    # Novelty/primacy + trigger-day (LinkedIn four biases).
    assert "novelty" in joined.lower()
    assert "trigger-day" in joined
    assert "LinkedIn" in joined
    # Peeking: the classic 26.1% false-positive example (Miller).
    assert "26.1%" in joined
    # CUPED covariate must be pre-exposure.
    assert "pre-exposure" in joined

    # The experimentation angle carries the same checks.
    ang6 = next(a for a in ECOMMERCE_ANALYSIS_ANGLES if a.angle_id == "ECM-ANG-06")
    checks = " ".join(ang6.statistical_or_domain_checks)
    assert "A/A tests" in checks
    assert "novelty/primacy" in checks
    assert "trigger-day" in checks
    assert "LinkedIn" in checks
    assert "pre-exposure" in checks
    assert "26.1%" in checks

    # ...and the compiled system prompt for an experiment dataset includes them.
    resp = _orchestrate("multi_arm_promo_srm")
    prompt = resp.primary_harness.system_prompt_directive
    assert "A/A" in prompt
    assert "26.1%" in prompt
    assert "novelty" in prompt
    assert "trigger-day" in prompt


def test_novelty_primacy_trigger_day_note_when_timestamp_and_arm_columns_exist() -> None:
    """R7/P1.9 (L10 F6/F7): when timestamp + arm columns coexist, the SRM
    finding must carry the novelty/primacy + trigger-day note; without a
    timestamp column the note must not appear."""
    harness = EcommerceHarness()
    rows = [
        {
            "session_id": f"NP-{i}",
            "user_id": f"NU-{i}",
            "variant": "control" if i % 2 == 0 else "treatment",
            "event_timestamp": f"2025-06-{(i % 28) + 1:02d} 10:00:00",
            "converted": i % 3 == 0,
        }
        for i in range(12)
    ]
    profile = profile_tabular_data("ab_test_with_exposure_timestamps", rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}
    srm = findings["ECM-FIND-01"]
    assert "novelty/primacy and trigger-day effects" in srm.interpretation
    assert "LinkedIn taxonomy" in srm.interpretation
    assert "first-exposure-day cohorts" in srm.interpretation

    # Negative control: same rows without the timestamp column -> no note.
    rows_no_ts = [{k: v for k, v in r.items() if k != "event_timestamp"} for r in rows]
    profile_no_ts = profile_tabular_data("ab_test_without_timestamps", rows_no_ts)
    findings_no_ts = {
        f.finding_id: f for f in harness.compute_real_data_findings(profile_no_ts, sample_rows=rows_no_ts)
    }
    assert "novelty/primacy" not in findings_no_ts["ECM-FIND-01"].interpretation


def test_cuped_pre_exposure_wording_in_find_14() -> None:
    """R7/P1.9 (L10 F9): ECM-FIND-14 must state the covariate must be measured
    strictly PRE-EXPOSURE (never post-assignment) and call out the no-pre-period
    (new-user) share instead of asserting the adjustment is unconditionally safe."""
    resp = _orchestrate("checkout_cuped_uplift")
    findings = {f.finding_id: f for f in resp.primary_harness.real_data_findings}
    cuped = findings["ECM-FIND-14"]
    assert "PRE-EXPOSURE" in cuped.interpretation
    assert "post-assignment covariate biases theta" in cuped.interpretation
    assert "no pre-period data (new users get no adjustment)" in cuped.interpretation
    assert "pre-exposure" in cuped.recommended_action
    # The causally-safe assertion is gone.
    assert "causally safe" not in cuped.interpretation


def test_bgnbd_line_item_grain_warning_and_holdout_caveat() -> None:
    """R7/P3 (L10 F6/F14): on a line-item-grain BG/NBD table (frequency counted
    per line item, customers repeated across order lines), ECM-FIND-15 must fire
    with the GRAIN WARNING (line-level frequency understates dropout; order-
    keyed input required) plus the holdout / archived-lifetimes caveat. The
    one-row-per-customer fixture gets the holdout caveat but NO grain warning."""
    resp = _orchestrate("bg_nbd_line_item_grain")
    payload = resp.primary_harness
    findings = {f.finding_id: f for f in payload.real_data_findings}
    assert "ECM-FIND-15" in findings
    bgnbd = findings["ECM-FIND-15"]
    assert "GRAIN WARNING" in bgnbd.interpretation
    assert "line-item-grain" in bgnbd.interpretation
    assert "one-row-per-customer" in bgnbd.interpretation
    assert "understate dropout" in bgnbd.interpretation
    assert "order keys" in bgnbd.interpretation
    # Holdout sanity + archived reference library caveat.
    assert "holdout window" in bgnbd.interpretation
    assert "`lifetimes` library is archived (2024-06-28)" in bgnbd.interpretation
    assert "treat fit params as approximate" in bgnbd.interpretation
    assert "ORDERS" in bgnbd.recommended_action
    assert "holdout window" in bgnbd.recommended_action

    # Negative control: the customer-grain fixture must NOT warn.
    resp_clean = _orchestrate("bg_nbd_customer_clv")
    clean = {f.finding_id: f for f in resp_clean.primary_harness.real_data_findings}
    assert "GRAIN WARNING" not in clean["ECM-FIND-15"].interpretation
    # ...but still carries the holdout caveat (applies to every fit).
    assert "holdout window" in clean["ECM-FIND-15"].interpretation


def test_stockout_zeros_are_censored_demand_wording() -> None:
    """R7/P3 (L10 F8): wherever the ecommerce playbooks mention stockouts, the
    wording must classify stockout zeros as CENSORED demand (not outliers, not
    true zeros) with un-censoring / Croston guidance — never outlier spikes."""
    checks_blob = " ".join(
        check for angle in ECOMMERCE_ANALYSIS_ANGLES for check in angle.statistical_or_domain_checks
    )
    insights_blob = " ".join(c.anti_pattern_to_avoid for c in ECOMMERCE_COMPETITION_INSIGHTS)
    blob = checks_blob + " " + insights_blob

    assert "stockout" in blob.lower()
    assert "CENSORED demand" in blob
    assert "not outliers" in blob
    assert "not true zeros" in blob
    assert "Croston" in blob
    assert "un-censor" in blob
    # The stockout-as-outlier framing must be gone.
    assert "outlier spike" not in blob.lower()
