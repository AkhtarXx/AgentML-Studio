"""Deep domain knowledge playbooks for E-Commerce, Retail & Customer Lifecycle data analysis.

Inspired by winning Kaggle solutions (H&M Personalized Fashion Recommendations, Instacart Market Basket
Analysis, Olist E-Commerce, Google Analytics Customer Revenue Prediction) and modern digital retail analytics.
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
    "customer_retention_clv_and_rfm",
    "merchandising_basket_and_conversion_funnel",
    "experimentation_ab_testing_and_promotions",
)

# Keywords and weights for overall e-commerce / retail affinity detection
ECOMMERCE_AFFINITY_KEYWORDS: dict[str, float] = {
    "order": 1.0,
    "order_id": 1.3,
    "order_status": 1.3,
    "order_purchase_timestamp": 1.5,
    "order_delivered_customer_date": 1.5,
    "order_estimated_delivery_date": 1.5,
    "review_score": 1.3,
    "payment_value": 1.2,
    "freight_value": 1.3,
    "customer_unique_id": 1.3,
    "cart": 1.3,
    "checkout": 1.3,
    "basket": 1.3,
    "sku": 1.2,
    "product": 1.0,
    "product_id": 1.2,
    "article_id": 1.4,
    "t_dat": 1.3,
    "sales_channel_id": 1.4,
    "item_price": 1.2,
    "unit_price": 1.1,
    "gmv": 1.4,
    "aov": 1.4,
    "clv": 1.4,
    "ltv_customer": 1.3,
    "rfm": 1.5,
    "recency": 1.3,
    "frequency": 1.0,
    "monetary": 1.0,
    "conversion": 1.2,
    "conversion_rate": 1.3,
    "funnel": 1.3,
    "session": 1.1,
    "session_id": 1.2,
    "add_to_cart": 1.4,
    "add_to_cart_order": 1.5,
    "reordered": 1.5,
    "days_since_prior_order": 1.5,
    "order_dow": 1.3,
    "order_hour_of_day": 1.3,
    "page_view": 1.2,
    "bounce": 1.1,
    "coupon": 1.1,
    "discount": 1.1,
    "promo_code": 1.2,
    "ab_test": 1.4,
    "variant": 1.2,
    "experiment": 1.1,
    "treatment": 1.0,
    "control": 0.9,
    "churn": 1.1,
    "retention": 1.2,
    "reorder": 1.3,
    "aisle": 1.2,
    "aisle_id": 1.3,
    "department": 0.9,
    "department_id": 1.1,
    "merchandising": 1.3,
    "click": 1.0,
    "impression": 1.1,
    "roas": 1.3,
    "cac": 1.3,
    "fullvisitorid": 1.5,
    "visitnumber": 1.3,
    "channelgrouping": 1.4,
    "totals_pageviews": 1.5,
    "totals_timeonsite": 1.4,
    "totals_transactionrevenue": 1.5,
    "invoiceno": 1.3,
    "stockcode": 1.5,
    "invoicedate": 1.2,
    "unitprice": 1.4,
    "customerid": 1.3,
    "experiment_id": 1.4,
    "pre_exp_gmv_30d": 1.5,
    "order_gmv": 1.5,
    "subscriber_id": 1.4,
    "subscription_plan": 1.4,
    "first_order_date": 1.4,
    "mrr_usd": 1.3,
    "cac_usd": 1.4,
    "ltv_realized": 1.5,
    "discount_code": 1.3,
    "churned_subscriber": 1.4,
    "asin": 1.5,
    "seller_id": 1.4,
    "glance_views": 1.5,
    "buy_box_win_pct": 1.6,
    "unit_session_percentage": 1.5,
    "ordered_product_sales": 1.5,
    "return_rate_pct": 1.4,
    "campaign_id": 1.3,
    "ad_group_id": 1.4,
    "user_cookie_id": 1.4,
    "ad_spend_usd": 1.4,
    "add_to_cart_events": 1.5,
    "attributed_gmv_7d": 1.5,
    "regular_price": 1.4,
    "promo_price": 1.5,
    "discount_depth_pct": 1.5,
    "endcap_display_flag": 1.4,
    "gross_margin_usd": 1.3,
    "pdp_views": 1.5,
    "add_to_cart_count": 1.5,
    "checkout_started": 1.5,
    "payment_submitted": 1.4,
    "order_completed": 1.4,
    "cart_value_usd": 1.5,
    "rma_id": 1.4,
    "item_category": 1.3,
    "refund_claimed_usd": 1.4,
    "days_to_return": 1.4,
    "historical_return_ratio": 1.4,
    "wardrobing_fraud_flag": 1.5,
    "loyalty_member_id": 1.4,
    "tier_level": 1.3,
    "recency_days": 1.4,
    "purchase_frequency_12m": 1.5,
    "monetary_spend_12m": 1.5,
    "points_redeemed": 1.4,
    "predicted_clv_12m": 1.6,
    "first_touch_utm": 1.5,
    "last_touch_utm": 1.5,
    "marketing_touches": 1.3,
    "cac_spend_usd": 1.5,
    "first_order_gmv": 1.5,
    "repeat_gmv_90d": 1.5,
    "net_contribution_usd": 1.3,
    "flash_sale_id": 1.5,
    "queue_wait_seconds": 1.3,
    "cart_size": 1.5,
    "sku_unit_price": 1.5,
    "checkout_latency_ms": 1.4,
    "purchased_gmv": 1.5,
}

# Sub-domain keyword signatures
SUB_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "customer_retention_clv_and_rfm": (
        "rfm",
        "recency",
        "recency_days",
        "frequency",
        "purchase_frequency_12m",
        "monetary",
        "monetary_spend_12m",
        "clv",
        "predicted_clv_12m",
        "ltv",
        "ltv_realized",
        "mrr_usd",
        "subscriber_id",
        "subscription_plan",
        "churned_subscriber",
        "loyalty_member_id",
        "points_redeemed",
        "first_order_gmv",
        "repeat_gmv_90d",
        "stockcode",
        "invoiceno",
        "unitprice",
        "customerid",
        "fullvisitorid",
        "totals_transactionrevenue",
        "churn",
        "retention",
        "cohort",
        "repeat_purchase",
        "reorder",
        "days_since_prior_order",
        "customer_id",
        "customer_unique_id",
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "review_score",
        "payment_value",
        "user_id",
        "buyer_id",
        "subscription",
        "loyalty",
        "tenure",
    ),
    "merchandising_basket_and_conversion_funnel": (
        "cart",
        "cart_size",
        "cart_value_usd",
        "add_to_cart",
        "add_to_cart_order",
        "add_to_cart_count",
        "pdp_views",
        "checkout_started",
        "payment_submitted",
        "order_completed",
        "reordered",
        "order_dow",
        "order_hour_of_day",
        "checkout",
        "checkout_latency_ms",
        "flash_sale_id",
        "sku_unit_price",
        "purchased_gmv",
        "asin",
        "seller_id",
        "glance_views",
        "buy_box_win_pct",
        "unit_session_percentage",
        "ordered_product_sales",
        "return_rate_pct",
        "rma_id",
        "refund_claimed_usd",
        "days_to_return",
        "historical_return_ratio",
        "wardrobing_fraud_flag",
        "basket",
        "sku",
        "product_id",
        "article_id",
        "t_dat",
        "sales_channel_id",
        "aisle",
        "aisle_id",
        "category",
        "funnel",
        "session_id",
        "page_view",
        "click",
        "impression",
        "abandon",
        "gmv",
        "aov",
        "quantity",
        "unit_price",
    ),
    "experimentation_ab_testing_and_promotions": (
        "ab_test",
        "experiment",
        "experiment_id",
        "pre_exp_gmv_30d",
        "variant",
        "treatment",
        "control",
        "promo",
        "promo_code",
        "regular_price",
        "promo_price",
        "discount_depth_pct",
        "endcap_display_flag",
        "coupon",
        "discount",
        "discount_code",
        "campaign",
        "campaign_id",
        "ad_group_id",
        "ad_spend_usd",
        "attributed_gmv_7d",
        "first_touch_utm",
        "last_touch_utm",
        "cac_spend_usd",
        "srm",
        "cuped",
        "pre_experiment",
        "uplift",
        "roas",
        "cac",
        "markdown",
    ),
}

# Critical field pattern templates matched dynamically against DatasetProfile columns
CRITICAL_FIELD_PATTERNS: list[dict[str, Any]] = [
    {
        "field_pattern": r"(customer_id|customer_unique_id|user_id|buyer_id|shopper_id|visitor_id|member_id|client_id)",
        "keywords": (
            "customer_id",
            "customer_unique_id",
            "user_id",
            "buyer_id",
            "shopper_id",
            "visitor_id",
            "member_id",
            "client_id",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Customer entity identifier anchors RFM (Recency, Frequency, Monetary) scoring, BG/NBD + Gamma-Gamma "
            "Customer Lifetime Value (CLV), cohort retention matrices, and user-level A/B experiment randomization."
        ),
        "handling_instruction": (
            "Aggregate transaction history per `customer_id` (inter-purchase time, order count, basket value, category "
            "affinity); enforce `GroupKFold(groups=customer_id)` or temporal cutoff splits so user history never leaks."
        ),
        "pitfalls": [
            "Using raw `customer_id` integers or hashes as direct numerical features in tree models.",
            "Splitting sessions or orders of the same user across train and test folds in user-level propensity models.",
        ],
    },
    {
        "field_pattern": r"(order_id|transaction_id|basket_id|invoice_no|session_id|visit_id|add_to_cart_order|reordered)",
        "keywords": ("order_id", "basket_id", "invoice_no", "session_id", "visit_id", "add_to_cart_order", "reordered"),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Order and session grouping keys define basket boundaries for Average Order Value (AOV = GMV / Orders), "
            "Units Per Transaction (UPT), co-purchase association rules (Market Basket Lift), and funnel stage conversion."
        ),
        "handling_instruction": (
            "Group line-items by `order_id` to compute basket size, distinct SKU count, and cross-category co-occurrence; "
            "group clickstream events by `session_id` to trace `view -> add_to_cart -> checkout -> purchase` transitions."
        ),
        "pitfalls": [
            "Computing AOV across line-item rows without first aggregating line items to the `order_id` level.",
            "Including automated bot/crawler sessions (>500 views/minute or zero dwell time) in conversion denominators.",
        ],
    },
    {
        "field_pattern": r"(product_id|sku|sku_id|article_id|item_id|category|aisle|aisle_id|department|department_id|brand|sales_channel_id)",
        "keywords": (
            "product_id",
            "sku",
            "sku_id",
            "article_id",
            "item_id",
            "category",
            "aisle",
            "aisle_id",
            "department",
            "department_id",
            "brand",
            "sales_channel_id",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Catalog hierarchy and SKU identifiers drive H&M/Instacart repeat-purchase probability, item-to-item "
            "collaborative filtering, cross-sell affinity, and Pareto concentration (top 20% SKUs driving 80% GMV)."
        ),
        "handling_instruction": (
            "Engineer `(user_id, product_id)` interaction features (user's historical reorder rate for this SKU, "
            "days since last bought this SKU, streak count) and item popularity decay over 7d/14d/28d windows."
        ),
        "pitfalls": [
            "One-hot encoding tens of thousands of raw SKUs instead of using frequency, co-purchase embeddings, or smoothed out-of-fold target encoding.",
        ],
    },
    {
        "field_pattern": r"(price|unit_price|item_price|payment_value|freight_value|amount|gmv|revenue|order_value|quantity|qty|discount|markdown|review_score)",
        "keywords": (
            "price",
            "unit_price",
            "item_price",
            "payment_value",
            "freight_value",
            "amount",
            "gmv",
            "revenue",
            "order_value",
            "quantity",
            "qty",
            "discount",
            "markdown",
            "review_score",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Core monetary, volume, and satisfaction drivers for Gross Merchandise Value (GMV), Net Revenue (after discounts/returns), "
            "price elasticity of demand, Olist review score cliff analysis, and Gamma-Gamma monetary value modeling."
        ),
        "handling_instruction": (
            "Verify `unit_price > 0` and `quantity > 0` for valid purchases (quarantine negative adjustments/returns "
            "into a separate return ledger); apply `log1p(revenue)` for Pareto-skewed spend prediction (Google Analytics GStore trick)."
        ),
        "pitfalls": [
            "Summing gross revenue together with negative return/cancellation rows without separating Gross vs Net GMV.",
            "Training RMSE regression directly on un-logged Pareto customer spend where 1% of whales dominate gradients.",
        ],
    },
    {
        "field_pattern": r"(recency|recency_days|frequency|frequency_orders|purchase_frequency_12m|monetary|monetary_spend_12m|monetary_total_usd|rfm_score|rfm_segment|clv|predicted_clv_12m|ltv_realized|p_alive)",
        "keywords": (
            "recency",
            "recency_days",
            "frequency",
            "frequency_orders",
            "purchase_frequency_12m",
            "monetary",
            "monetary_spend_12m",
            "monetary_total_usd",
            "rfm_score",
            "rfm_segment",
            "clv",
            "predicted_clv_12m",
            "ltv_realized",
            "p_alive",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Recency, Frequency, and Monetary value anchor RFM quintile segmentation, BG/NBD + Gamma-Gamma "
            "probabilistic Customer Lifetime Value, and churn-risk scoring; P(alive) and realized LTV quantify "
            "survival-adjusted customer worth."
        ),
        "handling_instruction": (
            "Compute RFM strictly under the observation cutoff `T_0` (Recency = T_0 - last order, Frequency = repeat "
            "orders, Monetary = mean net spend), then fit BG/NBD + Gamma-Gamma for forward CLV; verify the Gamma-Gamma "
            "independence assumption Corr(frequency, monetary) ~ 0 before combining them."
        ),
        "pitfalls": [
            "Naively extrapolating `spend x 12` into a linear CLV that ignores customer dropout probability.",
            "Computing RFM over the entire dataset timeframe and then predicting churn on the same timeframe (100% temporal leakage).",
        ],
    },
    {
        "field_pattern": r"(order_date|purchase_date|order_purchase_timestamp|order_delivered_customer_date|order_estimated_delivery_date|t_dat|event_timestamp|session_start|timestamp|days_since_prior_order)",
        "keywords": (
            "order_date",
            "purchase_date",
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
            "t_dat",
            "event_timestamp",
            "session_start",
            "timestamp",
            "days_since_prior_order",
            "created_at",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Timestamps govern Recency (days since last purchase), inter-purchase cadence, Olist delivery delay (`delivered - estimated`), "
            "cohort acquisition month, flash-sale seasonality, and strict temporal train/validation cutoffs."
        ),
        "handling_instruction": (
            "Define an explicit observation cutoff date `T_0`; compute all RFM and behavioral features strictly from "
            "`t <= T_0` and evaluate repeat purchase, churn, or CLV targets strictly in `(T_0, T_0 + H]`."
        ),
        "pitfalls": [
            "Computing RFM metrics over the entire dataset timeframe and then predicting churn on the same timeframe (100% temporal leakage).",
        ],
    },
    {
        "field_pattern": r"(variant|experiment_group|treatment|ab_group|promo_code|coupon|campaign|channel|utm_source)",
        "keywords": (
            "variant",
            "experiment_group",
            "treatment",
            "ab_group",
            "promo_code",
            "coupon",
            "campaign",
            "channel",
            "utm_source",
        ),
        "criticality": CriticalityLevel.RECOMMENDED,
        "reason": (
            "Experiment assignment and marketing attribution variables required for A/B test Sample Ratio Mismatch (SRM) "
            "checks, CUPED variance-reduced uplift estimation, and promotional incrementality."
        ),
        "handling_instruction": (
            "Run a Chi-Square Sample Ratio Mismatch (SRM) test on variant traffic allocation before evaluating uplift "
            "(threshold is the documented parameter `srm_p_threshold`, default p < 0.001); apply CUPED "
            "(`Y_adj = Y - theta * (X_pre - mean(X_pre))`) using a pre-experiment baseline-spend covariate that was "
            "measured strictly pre-exposure."
        ),
        "pitfalls": [
            "Evaluating A/B test conversion lift when SRM p-value < srm_p_threshold (default 0.001) indicates broken telemetry or redirect bucketing bias.",
            "Conditioning on post-treatment variables (e.g., filtering only active post-treatment buyers), which induces collider bias.",
            "Dropping sessions by in-experiment engagement as 'bots' - behaviour-based bot filtering caused the MSN carousel SRM; filter only on pre-exposure signals and compare per-arm bot rates.",
        ],
    },
]

# Fields that MUST be ignored, dropped, or quarantined due to leakage, bot noise, or PII
IGNORE_FIELD_PATTERNS: list[dict[str, Any]] = [
    {
        "field_pattern": r"(refund_date|refund_amount|refund_flag|refund_status|return_reason|return_status|return_flag|is_returned|cancellation_reason|cancellation_status|cancel_date|cancel_reason|chargeback_flag|post_checkout_status|delivery_actual_date)",
        "keywords": (
            "refund_date",
            "refund_amount",
            "refund_flag",
            "refund_status",
            "return_reason",
            "return_status",
            "return_flag",
            "is_returned",
            "cancellation_reason",
            "cancellation_status",
            "cancel_date",
            "cancel_reason",
            "chargeback_flag",
            "post_checkout_status",
            "delivery_actual_date",
        ),
        "criticality": CriticalityLevel.IGNORE_OR_DROP,
        "reason": (
            "SEVERE POST-CHECKOUT TARGET LEAKAGE: Refund dates, return reasons, cancellation codes, and actual delivery "
            "timestamps are only populated AFTER an order is completed and fulfilled."
        ),
        "handling_instruction": (
            "DROP IMMEDIATELY from conversion funnel, checkout propensity, and cart-abandonment models. Only use "
            "historical prior-order return rates aggregated strictly prior to the current session."
        ),
        "pitfalls": [
            "Including `refund_amount` or `delivery_actual_date` when predicting session purchase conversion leaks 100% of completed orders.",
        ],
    },
    {
        "field_pattern": r"(cart_token|checkout_token|csrf_token|raw_cookie|session_hash|click_uuid|impression_uuid|row_id)",
        "keywords": (
            "cart_token",
            "checkout_token",
            "csrf_token",
            "raw_cookie",
            "session_hash",
            "click_uuid",
            "impression_uuid",
            "row_id",
        ),
        "criticality": CriticalityLevel.IGNORE_OR_DROP,
        "reason": (
            "Ephemeral session tokens, checkout hashes, and event UUIDs have ~100% cardinality and zero predictive "
            "generalization across future sessions."
        ),
        "handling_instruction": (
            "Drop ephemeral tokens and UUIDs after sessionization and event deduplication."
        ),
        "pitfalls": [
            "Target-encoding or label-encoding unique cart/checkout tokens.",
        ],
    },
    {
        "field_pattern": r"(bot_flag|crawler_ua|is_bot|internal_qa_user|test_account|user_agent|shipping_street|billing_address_raw|credit_card_last4|email_raw|phone_raw)",
        "keywords": (
            "bot_flag",
            "crawler_ua",
            "is_bot",
            "internal_qa_user",
            "test_account",
            "user_agent",
            "shipping_street",
            "billing_address_raw",
            "credit_card_last4",
            "email_raw",
            "phone_raw",
        ),
        "criticality": CriticalityLevel.IGNORE_OR_DROP,
        "reason": (
            "Automated scraper/bot traffic, internal QA test orders, and raw browser user-agent strings severely "
            "distort conversion rates and AOV, while raw customer contact PII introduces privacy risk."
        ),
        "handling_instruction": (
            "Filter out rows where `is_bot == 1` or `test_account == 1` (or the user-agent matches a known crawler) "
            "before computing funnel metrics, then drop the flag, UA string, and raw PII columns."
        ),
        "pitfalls": [
            "Leaving scraper bot sessions in session-level conversion models, deflating conversion rate by 50-80%.",
        ],
    },
]

# Deep domain playbooks keyed by sub-domain
ECOMMERCE_PLAYBOOKS: dict[str, dict[str, Any]] = {
    "customer_retention_clv_and_rfm": {
        "title": "Customer Retention, RFM Segmentation & Probabilistic CLV (BG/NBD + Gamma-Gamma)",
        "description": (
            "Longitudinal customer lifecycle analytics combining Recency-Frequency-Monetary (RFM) quintile matrices, "
            "monthly acquisition cohort retention decay, BG/NBD + Gamma-Gamma Customer Lifetime Value (CLV), and "
            "log1p-transformed spend forecasting inspired by Google Analytics GStore and Olist E-Commerce benchmarks."
        ),
        "core_kpis": [
            "Customer Lifetime Value (CLV / LTV) & LTV:CAC Ratio",
            "30 / 60 / 90-Day Repeat Purchase & Cohort Retention Rate %",
            "RFM Segment Migration Matrix (Champions, Loyal, At-Risk, Hibernating)",
            "Inter-Purchase Time (IPT) & Purchase Velocity Acceleration",
            "Net Revenue Retention (NRR) & Gross Revenue Retention (GRR)",
        ],
        "regulatory_invariants": [
            "Strict observation window cutoff (`T_0`): RFM and behavioral features must be computed exclusively from `t <= T_0`, and future spend/churn labels from `(T_0, T_0 + H]`.",
            "Gamma-Gamma monetary model requires verifying weak correlation between purchase frequency and average order value.",
        ],
        "workflow": [
            "Temporal Cutoff & Bot/Return Hygiene: Separate completed orders from cancellations/returns, filter out bot/QA accounts, and establish observation cutoff `T_0`.",
            "Customer-Level RFM & Cadence Aggregation: Group by `customer_id` up to `T_0` to compute Recency (`T_0 - max(order_date)`), Frequency (distinct orders), Monetary (total & mean net spend), and inter-purchase interval std/trend.",
            "Acquisition Cohort Retention Matrix: Group users by first-purchase calendar month and compute M+1..M+12 active buyer retention and cumulative GMV per cohort.",
            "Probabilistic & GBDT CLV Modeling: Fit BG/NBD (or Pareto/NBD) for expected future transaction count plus Gamma-Gamma for expected basket value, alongside a `log1p(future_revenue)` LightGBM hurdle model.",
            "At-Risk & Churn Trigger Identification: Flag high-value buyers whose current recency exceeds `mean_ipt + 2 * std_ipt` for proactive win-back intervention.",
            "Out-of-Time & GroupKFold Validation: Validate predictions across rolling temporal cutoff dates and evaluate Root Mean Squared Logarithmic Error (RMSLE) and Top-Decile Whale Capture Rate.",
        ],
    },
    "merchandising_basket_and_conversion_funnel": {
        "title": "Merchandising Affinity, Market Basket Analysis & Conversion Funnel Optimization",
        "description": (
            "Session funnel (`View -> Add-to-Cart -> Checkout -> Purchase`) drop-off diagnostics, Market Basket "
            "co-purchase association rules (Support, Confidence, Lift), and personalized SKU reorder/recommendation "
            "engineering inspired by H&M Personalized Fashion and Instacart Market Basket winning solutions."
        ),
        "core_kpis": [
            "Session-to-Order Conversion Rate (CR%) & Cart Abandonment Rate %",
            "Average Order Value (AOV), Units Per Transaction (UPT), and Gross Merchandise Value (GMV)",
            "Market Basket Co-Purchase Lift (`P(A & B) / (P(A) * P(B))`)",
            "MEAN Average Precision @ K (MAP@12) / NDCG@K / Reorder F1-Score",
            "Return & Refund Rate % by SKU / Category",
        ],
        "regulatory_invariants": [
            "Post-checkout fields (`refund_amount`, `return_reason`, `delivery_actual_date`) must never enter session conversion or cart-abandonment models.",
            "Line-item prices and quantities must be strictly positive (`price > 0`, `quantity > 0`) before computing AOV and basket lift.",
        ],
        "workflow": [
            "Line-Item & Session Integrity Audit: Quarantine negative price/quantity adjustments, deduplicate event logs, and exclude high-frequency bot crawlers.",
            "Funnel Stage Drop-Off Attribution: Compute stage-to-stage transition rates (`Impression -> Click -> Add-to-Cart -> Checkout -> Purchase`) segmented by device, channel, and shipping fee threshold.",
            "User-x-Item Interaction & Time-Decay Features (Instacart/H&M Pattern): Compute user-item reorder probability, days since user last purchased item, purchase streak, and exponential time-decayed item popularity (last 7d vs 28d).",
            "Market Basket Co-Purchase Graph: Calculate pairwise SKU Support, Confidence, and Lift with minimum support pruning to identify anchor products and cross-sell bundles.",
            "Price & Return Drag Audit: Contrast Gross GMV vs Net Revenue after returns/refunds per SKU to expose high-return 'illusion bestsellers'.",
            "Temporal Holdout Validation: Evaluate next-basket ranking (`MAP@12` / `NDCG@K`) on the final 7-day or 28-day out-of-time transaction window.",
        ],
    },
    "experimentation_ab_testing_and_promotions": {
        "title": "Online Controlled Experiments (A/B Testing), SRM Diagnostics & Promotional Incrementality",
        "description": (
            "Rigorous experimentation and promotional analytics covering Sample Ratio Mismatch (SRM) chi-square gates, "
            "CUPED pre-experiment covariate variance reduction, non-parametric Mann-Whitney / bootstrap revenue intervals, "
            "and promotional cannibalization / discount elasticity."
        ),
        "core_kpis": [
            "Sample Ratio Mismatch (SRM) Chi-Square p-value (Blocker if p < srm_p_threshold - documented parameter, default 0.001; Statsig shades a warning below 0.01 for severity)",
            "CUPED-Adjusted Average Treatment Effect (ATE) & Relative Uplift %",
            "Incremental Gross Margin & Promotional ROAS (Return on Ad Spend)",
            "Guardrail Metrics (Cart Latency, Refund Rate, Unsubscribe Rate)",
        ],
        "regulatory_invariants": [
            "Randomization unit must match analysis unit (e.g., user-level randomization requires user-level clustered standard errors or aggregation).",
            "Never condition on post-treatment variables or evaluate uplift when Sample Ratio Mismatch (SRM) is violated.",
            "SRM is a symptom, not a verdict: diagnose root causes stage-by-stage - Fabijan et al. (KDD'19) catalogue 25 causes across assignment / execution / log-processing / triggering - and remember the SRM can itself be a treatment effect (telemetry/latency: a faster treatment experience logs more events).",
            "A/A validation: run periodic A/A tests (same experience in both arms) - a significant A/A result means broken instrumentation or randomization, not a win; do not read treatment effects until A/A behavior is clean.",
            "Novelty/primacy and trigger-day effects (LinkedIn four-bias taxonomy: design-imposed, self-selection, novelty, trigger-day) make short-window lifts non-stationary - compare first-exposure-day cohorts (week-1 vs later lift) before extrapolating to steady state.",
            "CUPED covariate must be measured strictly pre-exposure (before first treatment exposure): a post-assignment covariate biases theta, and units with no pre-period (new users) get no adjustment - report their share.",
            "Peeking: fixed-horizon p-values are invalid under continuous monitoring - stopping at the first 5%-significant read in a no-effect test yields a 26.1% false-positive rate (Miller's classic example; ~1% nominal needed for 10 peeks), approaching 100% with indefinite peeking; use always-valid inference such as mSPRT (Johari et al., KDD 2017 / Operations Research 2021) or a pre-committed interim-analysis schedule (IAB evidence hierarchy puts randomized experiments above every attribution model).",
            "Guardrail metrics (refund rate, checkout latency, unsubscribe rate) must be compared arm-vs-arm with pre-registered thresholds and a pre-set action for degradation - never judge the OEC alone (Kohavi ch. 21; Shopify/Amplitude guardrail convention).",
            "Attribution credit (`first_touch_utm`, `last_touch_utm`, `attributed_gmv_7d`, Shapley/MTA weights) is NOT causal incrementality - it only redistributes observed conversions (IAB/MMA: 'time-dependent weights do not get to true incrementality'); validate media lift only via holdouts, geo/ghost-ad experiments, or experiment-calibrated MMM (Gordon et al.: observational attribution was off ~3x in half of 15 Facebook studies).",
        ],
        "workflow": [
            "Sample Ratio Mismatch (SRM) Gate: Run a goodness-of-fit Chi-Square test comparing observed variant user counts against expected allocation ratios; halt causal claims if p < srm_p_threshold (documented parameter: default 0.001, metadata-overridable). Prefer full-population `arm_counts` + `expected_allocation` metadata; row-level arm shares are an advisory/low-confidence screen only (rows are not randomization units - heavy users mislead).",
            "Pre-Experiment Covariate Balance Check: Verify treatment and control groups are balanced on pre-experiment 28-day spend, tenure, and platform mix.",
            "CUPED Variance Reduction: Compute pre-experiment covariate `X_pre` (must be measured strictly pre-exposure - before first treatment exposure) and adjust outcome `Y_cuped = Y - theta * (X_pre - E[X_pre])` where `theta = Cov(Y, X_pre) / Var(X_pre)` to shrink confidence intervals by 30-50%; report the share of units with no pre-period.",
            "Heavy-Tail & Zero-Inflated Revenue Decomposition: Decompose revenue lift into (a) Binomial conversion rate test (propensity to buy) and (b) Log-transformed / Mann-Whitney / Bootstrap spend per converter.",
            "Heterogeneous Treatment Effects, Novelty & Trigger-Day Audit: Audit uplift across user RFM tiers, check post-promo dip (demand pulled forward vs truly incremental buyers), and compare first-exposure-day cohorts (week-1 vs later) to separate novelty/primacy and trigger-day effects from steady-state lift (LinkedIn four-bias taxonomy).",
            "A/A, Multiple Testing, Guardrail & Peeking Sign-Off: Confirm a clean recent A/A test before reading effects; apply Benjamini-Hochberg / Holm-Bonferroni correction across multi-variant arms, verify zero degradation on pre-registered guardrails (refund rate, checkout latency, unsubscribe) with pre-set action thresholds, and never read interim p-values without always-valid corrections (mSPRT) - peeking at 5% until first significance inflates false positives to 26.1%. Treat attribution-model credit (last-touch, Shapley, `attributed_gmv`) as descriptive only: per the IAB evidence hierarchy, incrementality requires randomized holdouts, geo experiments, or experiment-calibrated MMM - not MTA proxies.",
        ],
    },
}

# 6+ High-impact E-Commerce analysis angles
ECOMMERCE_ANALYSIS_ANGLES: list[AnalysisAngle] = [
    AnalysisAngle(
        angle_id="ECM-ANG-01",
        title="RFM Segmentation & Probabilistic Customer Lifetime Value (BG/NBD + Gamma-Gamma)",
        business_question=(
            "Which customer segments drive sustainable Net GMV, who are the high-value 'At-Risk' buyers slipping past "
            "their expected inter-purchase cadence, and what is the projected 90/365-day CLV per customer?"
        ),
        methodology=(
            "Enforce an observation cutoff `T_0`; compute Recency (`T_0 - last_order`), Frequency (repeat order count), "
            "Monetary (average basket value), and personal inter-purchase time (`IPT`) z-score; fit BG/NBD + Gamma-Gamma "
            "or a two-stage `log1p(spend)` hurdle model."
        ),
        statistical_or_domain_checks=[
            "Verify strict temporal separation between feature window (`t <= T_0`) and CLV target window (`t > T_0`).",
            "Check independence between frequency and monetary value before applying Gamma-Gamma.",
            "Measure Pareto concentration (% of Net GMV generated by top 1%, 5%, and 20% of customers).",
        ],
        key_metrics=[
            "Predicted 90d/365d CLV & LTV:CAC Ratio",
            "RFM Quintile Segment Share & Migration Rate",
            "Inter-Purchase Time (IPT) Z-Score Anomaly Rate",
            "Top-Decile Whale Capture Rate & RMSLE",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="ECM-ANG-02",
        title="Cohort Retention Decay & Repeat-Purchase Survival Analysis",
        business_question=(
            "Are newer monthly customer acquisition cohorts retaining and spending at healthier rates than historical "
            "cohorts, and where is the steepest drop-off between 1st, 2nd, and 3rd purchase?"
        ),
        methodology=(
            "Construct a triangular acquisition cohort matrix (`cohort_month x months_since_first_purchase`) tracking "
            "active buyer retention %, orders per active buyer, and cumulative Net GMV per acquired user."
        ),
        statistical_or_domain_checks=[
            "Adjust for right-censoring on recently acquired cohorts.",
            "Compare 1st-to-2nd order conversion rate within 30/60 days across acquisition channels and first-basket categories.",
        ],
        key_metrics=[
            "Month-1, Month-3, Month-6, Month-12 Cohort Retention %",
            "Second-Order Conversion Rate & Median Days to 2nd Purchase",
            "Net Revenue Retention (NRR) by Acquisition Cohort",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="ECM-ANG-03",
        title="Conversion Funnel Drop-Off & Cart Abandonment Diagnostics",
        business_question=(
            "At which exact step of the shopping journey (`View -> Add-to-Cart -> Checkout -> Purchase`) do sessions "
            "abandon, and what device, latency, or pricing/shipping friction drives abandonment?"
        ),
        methodology=(
            "Filter out bot/crawler sessions; reconstruct chronological session state transitions per `session_id` "
            "and model conditional transition probabilities across device types, traffic sources, and basket price tiers."
        ),
        statistical_or_domain_checks=[
            "Exclude automated bot/scraper sessions (>100 events/min or single-millisecond bounces) prior to rate calculation.",
            "Ensure post-checkout columns (`refund_amount`, `delivery_actual_date`) are excluded from cart conversion models.",
        ],
        key_metrics=[
            "Overall Session Conversion Rate (CR%)",
            "View-to-Cart %, Cart-to-Checkout %, and Cart Abandonment Rate %",
            "Revenue Lost in Abandoned Carts ($)",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="ECM-ANG-04",
        title="Market Basket Co-Purchase Lift & User-x-Item Reorder Affinity",
        business_question=(
            "Which product pairs exhibit strong cross-sell synergy (`Lift >> 1.0`), and which specific SKUs is each user "
            "most likely to purchase or reorder in their next session?"
        ),
        methodology=(
            "Aggregate line items by `order_id` to compute pairwise SKU Support, Confidence, and Lift; engineer "
            "H&M/Instacart `(user_id, product_id)` recency-weighted reorder features and recent 7d/28d velocity trends."
        ),
        statistical_or_domain_checks=[
            "Apply minimum support thresholds to filter noisy low-count SKU pairs.",
            "Account for catalog cold-start when evaluating item popularity decay; stockout zero-sales are CENSORED demand (not outliers, not true zeros) - exclude stockout periods from popularity-decay training/evaluation or un-censor demand (Croston / latent-demand recovery) instead of treating stockout zeros as observed demand.",
        ],
        key_metrics=[
            "Pairwise Co-Purchase Lift & Confidence",
            "Average Order Value (AOV) & Units Per Transaction (UPT)",
            "MAP@12 / NDCG@K / Reorder F1-Score",
        ],
        priority=2,
    ),
    AnalysisAngle(
        angle_id="ECM-ANG-05",
        title="Gross-to-Net Revenue Bridge & Return/Refund Abuse Audit",
        business_question=(
            "How much of Gross Merchandise Value (GMV) is eroded by discounts, cancellations, and serial returns, and "
            "which SKUs or buyer cohorts have negative net unit economics after return costs?"
        ),
        methodology=(
            "Reconcile Gross GMV -> Promotional Discounts -> Cancelled Orders -> Returned Merchandise -> Net Realized "
            "Revenue by SKU and customer; flag serial returners (return rate > 50% with high bracketing behavior)."
        ),
        statistical_or_domain_checks=[
            "Verify that negative return/adjustment rows are separated from positive purchase rows rather than naively averaged into unit prices.",
            "Audit return lag distribution (`return_date - purchase_date`) for return-window policy compliance.",
        ],
        key_metrics=[
            "Net-to-Gross GMV Realization Ratio %",
            "SKU Return Rate % & Refund Drag ($)",
            "Serial Returner / Wardrobing Customer Share %",
        ],
        priority=2,
    ),
    AnalysisAngle(
        angle_id="ECM-ANG-06",
        title="A/B Experiment Sample Ratio Mismatch (SRM), CUPED Uplift & Promo Elasticity",
        business_question=(
            "Is the A/B test or promotional campaign free of Sample Ratio Mismatch (SRM) bucketing bias, and what is "
            "the true variance-reduced incremental lift in conversion and net margin?"
        ),
        methodology=(
            "Execute a Chi-Square SRM test on observed vs expected variant counts; apply CUPED pre-experiment spend "
            "adjustment and evaluate both binomial conversion uplift and non-parametric spend per user."
        ),
        statistical_or_domain_checks=[
            "Block experiment interpretation if SRM Chi-Square `p < srm_p_threshold` (documented parameter, default 0.001); supply full-population `arm_counts` + `expected_allocation` metadata so the exact multi-arm chi-square is computed on assignment totals, not sample rows (row-level arm shares are advisory/low confidence - rows are not randomization units).",
            "Diagnose any SRM by stage - Fabijan et al. catalogue 25 root causes across assignment / execution / log-processing / triggering - and check whether the SRM is itself a treatment effect (telemetry/latency).",
            "Run periodic A/A tests (same experience in both arms): a significant A/A means broken instrumentation or randomization, never a win.",
            "When timestamp + arm columns coexist, compare first-exposure-day cohorts (week-1 vs later lift) to separate novelty/primacy and trigger-day effects (LinkedIn four-bias taxonomy: design-imposed, self-selection, novelty, trigger-day) from steady-state lift.",
            "CUPED covariate must be measured strictly pre-exposure (before first treatment exposure): a post-assignment covariate biases theta, and units with no pre-period (new users) get no adjustment - report their share.",
            "Compare pre-registered guardrail metrics (refund rate, checkout latency, unsubscribe rate) arm-vs-arm with pre-set action thresholds before any ship decision.",
            "Guard against peeking: fixed-horizon p-values are invalid under continuous monitoring (stopping at first 5% significance in a no-effect test yields 26.1% false positives) - use always-valid inference (mSPRT) or pre-committed interim schedules.",
            "Treat multi-touch attribution credit (`last_touch_utm`, `attributed_gmv`) as non-causal: per the IAB evidence hierarchy, incrementality comes from randomized experiments > counterfactual models > MTA proxies.",
            "Check for promotional cannibalization (post-promotion demand dip) and margin dilution.",
        ],
        key_metrics=[
            "SRM Chi-Square Statistic & p-value",
            "CUPED-Adjusted Relative Uplift % & 95% CI",
            "Incremental Net Margin & Promotional ROAS",
        ],
        priority=2,
    ),
]

# Quality gates for automated E-Commerce dataset validation
ECOMMERCE_QUALITY_GATES: list[QualityGate] = [
    QualityGate(
        gate_id="ECM-GATE-01",
        name="Post-Checkout Refund & Fulfillment Target Leakage Gate",
        severity="blocker",
        check_description=(
            "Scans dataset schema for post-checkout or post-fulfillment columns (`refund_date`, `refund_amount`, "
            "`return_reason`, `cancellation_reason`, `delivery_actual_date`, `chargeback_flag`) that leak order completion."
        ),
        validation_logic=(
            "Fail if any column name matches post-checkout refund/return/cancellation/delivery tokens."
        ),
        remediation=(
            "Drop post-checkout refund, return, cancellation, and delivery columns from conversion/checkout prediction "
            "features; only allow historical lagged return ratios computed strictly prior to the current session."
        ),
    ),
    QualityGate(
        gate_id="ECM-GATE-02",
        name="Positive Order Price, Quantity & GMV Integrity Gate",
        severity="blocker",
        check_description=(
            "Verifies that unit price, item price, quantity, order amount, and other monetary columns (sales, "
            "revenue, profit, gross, net_amount, spend, gmv, basket_value) do not contain negative or zero "
            "values mixed into purchase records without explicit return/adjustment separation."
        ),
        validation_logic=(
            "Inspect numeric values in `unit_price`, `item_price`, `price`, `quantity`, `qty`, `order_amount`, "
            "`gmv`, `sales`, `profit`, `revenue`, `gross`, `net_amount`, `amount`, `spend`, `basket_value`; "
            "fail if any observed price/quantity <= 0 or order amount / margin < 0."
        ),
        remediation=(
            "Separate negative return/credit-memo rows (including negative-profit loss-making line items, which "
            "are refund-like erosion) and zero-price free-gift rows from standard purchase line items "
            "before computing AOV, price elasticity, or basket totals."
        ),
    ),
    QualityGate(
        gate_id="ECM-GATE-03",
        name="A/B Experiment Sample Ratio Mismatch (SRM) & Imbalance Gate",
        severity="blocker",
        check_description=(
            "Checks experiment variant / treatment / control allocation in sample rows or metadata for Sample Ratio "
            "Mismatch (SRM) where observed traffic split deviates severely from the expected allocation."
        ),
        validation_logic=(
            "If variant/treatment/ab_group column is present, run the SRM screen: exact chi-square p < "
            "srm_p_threshold - a documented parameter (default 0.001, metadata-overridable via `srm_p_threshold`; "
            "Statsig shades an SRM warning below p<0.01 depending on severity, so the threshold is a convention, "
            "not a universal constant). Full-population contract (RECOMMENDED, authoritative): pass `arm_counts` "
            "({arm: assigned_users}) plus optional `expected_allocation` ({arm: share}) in metadata to compute the "
            "exact Pearson chi-square for ANY number of arms on assignment totals. When only row-level arm shares are "
            "available, the <20%/>80% row-share skew and the row-level chi-square are reported as ADVISORY / LOW "
            "CONFIDENCE (rows are not randomization units - heavy users mislead). A legacy pre-computed `srm_p_value` "
            "metadata scalar is still honored."
        ),
        remediation=(
            "Halt A/B test uplift analysis and debug the bucketing pipeline stage-by-stage: Fabijan et al. (KDD'19) "
            "catalogue 25 SRM root causes across assignment / execution / log-processing / triggering (asymmetric "
            "bot filtering is one documented cause - filter bots only by pre-exposure signals and compare per-arm "
            "bot rates). Note the SRM can itself be a treatment effect (telemetry/latency: a faster treatment "
            "experience logging more events), and validate instrumentation with periodic A/A tests (a significant "
            "A/A means broken instrumentation or randomization). After the SRM is fixed, evaluate lift with "
            "CUPED-adjusted (pre-exposure covariate) outcomes under a fixed-horizon or always-valid (mSPRT) stopping "
            "rule - never with peeked p-values."
        ),
    ),
    QualityGate(
        gate_id="ECM-GATE-04",
        name="Cancelled/Returned Order GMV Inflation & Funnel Invariant Gate",
        severity="warning",
        check_description=(
            "Detects cancelled, unavailable, refunded, or returned orders "
            "(`order_status in ('cancelled', 'unavailable', 'returned', 'refunded')`) "
            "mixed into active GMV totals, or funnel inversions (`purchases > add_to_carts > page_views`)."
        ),
        validation_logic=(
            "Fail if sample_rows contain cancelled/unavailable/returned order_status rows mixed with positive GMV/revenue, "
            "or if downstream funnel conversions exceed upstream cart/view counts."
        ),
        remediation=(
            "Filter to `order_status == 'delivered'/'completed'` before computing Realized Net GMV and AOV (unavailable "
            "orders never shipped and canceled orders never realized revenue), and ensure "
            "session funnel events follow monotonic stage counts."
        ),
    ),
    QualityGate(
        gate_id="ECM-GATE-05",
        name="Bot Traffic, Scraper & Extreme Session Velocity Gate",
        severity="warning",
        check_description=(
            "Detects presence of un-filtered bot/crawler flags (`is_bot == 1`, `test_account == 1`), IAB/ABC-style "
            "crawler user-agent substrings, or superhuman session event rates that distort conversion rate and AOV."
        ),
        validation_logic=(
            "Check if `is_bot`/`bot_flag`/`test_account` contains positive flags in sample rows, if `user_agent` "
            "matches the IAB-style crawler substring list (Googlebot, SemrushBot, facebookexternalhit, Apache-HttpClient, "
            "headless/automation frameworks, uptime monitors, ...), or if session velocity is superhuman: events / "
            "(`session_duration_sec` / 60) > 300 events/min (5/sec) on any row, or absolute counts >= 500 events."
        ),
        remediation=(
            "Filter ONLY by pre-exposure signals (user-agent/IP at first exposure); NEVER drop sessions by "
            "in-experiment engagement - behaviour-based bot filtering caused the MSN carousel SRM and flipped the "
            "ship decision (the most-engaged treatment users were classified as bots). Compare per-arm bot rates "
            "before and after any filtering (Booking.com fixes bot status at first exposure and disallows later "
            "changes), then stitch guest sessions via deterministic device/email resolution."
        ),
    ),
    QualityGate(
        gate_id="ECM-GATE-06",
        name="Customer Entity GroupKFold & Temporal Cutoff Split Gate",
        severity="info",
        check_description=(
            "Verifies presence of customer/session entity keys (`customer_id`, `user_id`, `order_id`) and timestamps "
            "(`order_date`, `event_timestamp`) to enforce leak-free temporal cutoff `T_0` and `GroupKFold` splitting."
        ),
        validation_logic=(
            "Check for customer/order entity key and timestamp column; detect repeated customer rows in `sample_rows`."
        ),
        remediation=(
            "Enforce a strict observation cutoff timestamp `T_0` for RFM/CLV features and group cross-validation folds "
            "by `customer_id` (`GroupKFold`)."
        ),
    ),
]

# Competition-proven insights from Kaggle winning notebooks
ECOMMERCE_COMPETITION_INSIGHTS: list[CompetitionInsight] = [
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle H&M Personalized Fashion Recommendations (1st Place & Grandmaster Solutions)",
        winning_technique=(
            "Combine candidate generation (user's historical repurchases, exponential time-decay popularity over last "
            "7/14/28 days, item2vec / co-purchase pairs, and age-cohort trending items) with a LightGBM LambdaRank "
            "ranker using `(user, item)` time-since-last-purchase and visual/text embedding cosine similarity."
        ),
        when_to_apply=(
            "Next-purchase product recommendation, personalized merchandising, and catalog ranking with short seasonal lifecycles."
        ),
        anti_pattern_to_avoid=(
            "Computing global all-time item popularity instead of recency-weighted 7-day popularity (fashion & retail "
            "catalogs experience rapid stockout and seasonal decay; during stockouts the zero-sales are CENSORED "
            "demand, not true zeros - un-censor demand before popularity metrics, never winsorize stockout zeros "
            "as outliers)."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle Instacart Market Basket Analysis (1st Place Solution)",
        winning_technique=(
            "Engineer `(user_id, product_id)` interaction features: user's specific reorder probability for that item, "
            "orders since last purchasing that item, hour-of-day and day-of-week reorder streaks, difference between "
            "`days_since_prior_order` and the item's typical repurchase period, plus dynamically optimized expected-F1 "
            "basket size thresholding."
        ),
        when_to_apply=(
            "Grocery, consumable, SaaS usage, and replenishment retail where repeat basket prediction drives retention."
        ),
        anti_pattern_to_avoid=(
            "Using a fixed 0.50 probability cutoff for basket inclusion instead of maximizing expected F1/utility per order."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle Olist E-Commerce & Marketplace Customer Satisfaction Benchmark",
        winning_technique=(
            "Engineer delivery delay cliff features (`actual_delivery_date - estimated_delivery_date`, where any delay "
            "`> 0` triggers a non-linear collapse in review score and repeat purchase rate), freight-to-item-price ratio "
            "(`freight_value / price`), and seller historical on-time fulfillment SLA score."
        ),
        when_to_apply=(
            "Marketplace retail, physical goods e-commerce, and post-purchase customer churn / NPS modeling."
        ),
        anti_pattern_to_avoid=(
            "Modeling only total transit time (`delivered - purchased`) while ignoring promise miss (`delivered - estimated`), "
            "which is the primary psychological driver of 1-star reviews and churn."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle Google Analytics Customer Revenue Prediction (1st Place Solution)",
        winning_technique=(
            "Model `log1p(future_revenue)` using a two-stage Hurdle / Tweedie GBDT across sliding temporal windows "
            "(features aggregated strictly over 168-day lookback window `<= T_0`, predicting spend in `[T_0 + gap, T_0 + gap + 60d]`), "
            "incorporating session gap velocity (`date - prev_session_date`) and out-of-fold user-level aggregation."
        ),
        when_to_apply=(
            "Customer Lifetime Value (CLV) and future revenue prediction where 98%+ of visitors spend $0 and buyers "
            "follow a heavy-tailed Pareto distribution."
        ),
        anti_pattern_to_avoid=(
            "Predicting raw dollar spend without `log1p` transformation or failing to align validation folds with the "
            "exact temporal gap of the production prediction horizon."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Online Controlled Experiments (Microsoft / Booking.com / Netflix A/B Testing Benchmarks)",
        winning_technique=(
            "Mandatory pre-flight Sample Ratio Mismatch (SRM) Chi-Square test (blocker at p < 0.001 default "
            "threshold - a documented parameter; Statsig warns below 0.01 for severity) followed by CUPED "
            "(Controlled-experiment Using Pre-Experiment Data) variance reduction using a pre-exposure 28-day "
            "baseline-spend covariate and user-clustered bootstrap / delta-method standard errors."
        ),
        when_to_apply=(
            "All e-commerce checkout, pricing, recommendation, and promotional A/B experiments."
        ),
        anti_pattern_to_avoid=(
            "Running t-tests on session-level conversion when randomization was performed at the `user_id` level (violates "
            "i.i.d. assumption and inflates Type-I false positive rates)."
        ),
    ),
]
