"""Real-world Kaggle competition schema and edge-case tests for EcommerceHarness."""

from __future__ import annotations

from libs.harness_core.models import ColumnSchema, DatasetProfile, IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.ecommerce_harness.harness import EcommerceHarness


def test_olist_instacart_hm_and_ab_srm_competition_schemas() -> None:
    harness = EcommerceHarness()

    # 1. Kaggle Olist E-Commerce schema with delivery delay vs review score cliff & cancelled GMV erosion
    olist_rows = [
        {
            "order_id": "O1",
            "customer_unique_id": "CU1",
            "order_status": "delivered",
            "order_purchase_timestamp": "2025-01-01 10:00:00",
            "order_delivered_customer_date": "2025-01-05 14:00:00",
            "order_estimated_delivery_date": "2025-01-08 00:00:00",  # On-time (-2.4 days)
            "review_score": 5,
            "payment_value": "$120.00",
            "freight_value": "$15.00",
        },
        {
            "order_id": "O2",
            "customer_unique_id": "CU1",
            "order_status": "delivered",
            "order_purchase_timestamp": "2025-01-10 11:00:00",
            "order_delivered_customer_date": "2025-01-12 09:00:00",
            "order_estimated_delivery_date": "2025-01-15 00:00:00",  # On-time
            "review_score": 5,
            "payment_value": "$80.00",
            "freight_value": "$10.00",
        },
        {
            "order_id": "O3",
            "customer_unique_id": "CU2",
            "order_status": "delivered",
            "order_purchase_timestamp": "2025-01-03 08:00:00",
            "order_delivered_customer_date": "2025-01-20 18:00:00",
            "order_estimated_delivery_date": "2025-01-10 00:00:00",  # Late (+10.75 days)
            "review_score": 1,
            "payment_value": "$200.00",
            "freight_value": "$25.00",
        },
        {
            "order_id": "O4",
            "customer_unique_id": "CU3",
            "order_status": "cancelled",
            "order_purchase_timestamp": "2025-01-04 09:00:00",
            "order_delivered_customer_date": "N/A",
            "order_estimated_delivery_date": "2025-01-12 00:00:00",
            "review_score": 1,
            "payment_value": "$100.00",  # Cancelled order eroding 20% of $500 Gross GMV!
            "freight_value": "$12.00",
        },
    ]
    olist_profile = profile_tabular_data("olist_orders_dataset", olist_rows)
    assert harness.detect_affinity(olist_profile) >= 0.80
    assert harness.detect_sub_domain(olist_profile) == "customer_retention_clv_and_rfm"

    olist_payload = harness.build_harness_payload(olist_profile, sample_rows=olist_rows)
    assert olist_payload.industry == IndustryType.ECOMMERCE
    findings = {f.finding_id: f for f in olist_payload.real_data_findings}

    # ECM-FIND-02: Gross GMV = 500, Cancelled = 100 -> 20.0% erosion
    assert "ECM-FIND-02" in findings
    assert findings["ECM-FIND-02"].metric_value == 20.0

    # ECM-FIND-03: On-time avg review = 5.0, Late avg review = 1.0 -> +4.0 star cliff delta
    assert "ECM-FIND-03" in findings
    assert findings["ECM-FIND-03"].metric_value == 4.0

    # ECM-FIND-04: AOV = 500 / 4 = 125.0
    assert "ECM-FIND-04" in findings
    assert findings["ECM-FIND-04"].metric_value == 125.0

    # 2. Kaggle Instacart & H&M schemas
    instacart_rows = [
        {"order_id": 10, "user_id": 1, "product_id": 49683, "add_to_cart_order": 1, "reordered": 1, "days_since_prior_order": 7, "order_dow": 2, "order_hour_of_day": 14, "aisle_id": 83},
        {"order_id": 10, "user_id": 1, "product_id": 13176, "add_to_cart_order": 2, "reordered": 1, "days_since_prior_order": 7, "order_dow": 2, "order_hour_of_day": 14, "aisle_id": 24},
        {"order_id": 11, "user_id": 2, "product_id": 21137, "add_to_cart_order": 1, "reordered": 0, "days_since_prior_order": 30, "order_dow": 0, "order_hour_of_day": 10, "aisle_id": 24},
    ]
    instacart_profile = profile_tabular_data("instacart_order_products_prior", instacart_rows)
    assert harness.detect_affinity(instacart_profile) >= 0.80
    assert harness.detect_sub_domain(instacart_profile) == "merchandising_basket_and_conversion_funnel"

    hm_rows = [
        {"customer_id": "HM1", "article_id": "0706016001", "t_dat": "2025-02-01", "price": 0.0338, "sales_channel_id": 2},
        {"customer_id": "HM1", "article_id": "0706016002", "t_dat": "2025-02-05", "price": 0.0508, "sales_channel_id": 2},
    ]
    hm_profile = profile_tabular_data("hm_transactions_train", hm_rows)
    assert harness.detect_affinity(hm_profile) >= 0.75
    assert harness.detect_sub_domain(hm_profile) == "merchandising_basket_and_conversion_funnel"


def test_ab_test_srm_chi_square_dirty_strings_and_degenerate_inputs() -> None:
    harness = EcommerceHarness()

    # 18 control vs 2 treatment -> Pearson chi2 = ((18-10)^2/10 + (2-10)^2/10) = 12.8 (p = 0.000347 < 0.001)
    ab_rows = [
        {"user_id": f"U{i}", "variant": "control" if i < 18 else "treatment", "conversion_rate": 0 if i < 18 else 1, "unit_price": "$25.00" if i > 0 else "($10.00)"}
        for i in range(20)
    ]
    ab_profile = profile_tabular_data("ab_test_checkout_srm", ab_rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(ab_profile, sample_rows=ab_rows)}
    assert gates["ECM-GATE-02"].passed is False  # Negative ($10.00) unit_price caught!
    assert gates["ECM-GATE-03"].passed is False  # SRM caught!

    findings = {f.finding_id: f for f in harness.compute_real_data_findings(ab_profile, sample_rows=ab_rows)}
    assert "ECM-FIND-01" in findings
    assert findings["ECM-FIND-01"].severity == "critical"
    assert findings["ECM-FIND-01"].metric_value == 12.8

    # Degenerate empty dataset and single empty dict row
    empty_profile = DatasetProfile(dataset_name="empty_ecom", row_count=0, column_count=0, columns=[])
    assert harness.compute_real_data_findings(empty_profile, sample_rows=[]) == []
    assert harness.compute_real_data_findings(empty_profile, sample_rows=[{}]) == []

    # Profile-only execution (sample_rows=None)
    profile_only = DatasetProfile(
        dataset_name="ecom_profile_only",
        row_count=4,
        column_count=3,
        columns=[
            ColumnSchema(name="customer_id", dtype="identifier", sample_values=["C1", "C1", "C2", "C3"]),
            ColumnSchema(name="order_id", dtype="identifier", sample_values=["O1", "O2", "O3", "O4"]),
            ColumnSchema(name="payment_value", dtype="numeric", sample_values=[50.0, 70.0, 40.0, 40.0]),
        ],
    )
    po_findings = harness.compute_real_data_findings(profile_only, sample_rows=None)
    assert len(po_findings) >= 2
