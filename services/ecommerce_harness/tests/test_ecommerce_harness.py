"""Unit and integration tests for the E-Commerce, Retail & Customer Lifecycle Harness microservice."""

from __future__ import annotations

from fastapi.testclient import TestClient

from libs.harness_core.models import (
    ColumnSchema,
    CriticalityLevel,
    DatasetProfile,
    IndustryType,
)
from libs.harness_core.profiler import profile_tabular_data
from services.ecommerce_harness.app import app
from services.ecommerce_harness.harness import EcommerceHarness
from services.ecommerce_harness.playbooks import SUB_DOMAINS

client = TestClient(app)


def _build_rfm_clv_profile() -> DatasetProfile:
    cols = [
        ColumnSchema(name="customer_id", dtype="identifier", unique_count=200, sample_values=["U001", "U001", "U002"]),
        ColumnSchema(name="order_id", dtype="identifier", unique_count=450, sample_values=["ORD-101", "ORD-102"]),
        ColumnSchema(name="order_date", dtype="datetime", unique_count=90, sample_values=["2025-01-10", "2025-02-14"]),
        ColumnSchema(name="recency_days", dtype="numeric", unique_count=60, sample_values=[5, 18, 64]),
        ColumnSchema(name="frequency_orders", dtype="numeric", unique_count=15, sample_values=[1, 4, 12]),
        ColumnSchema(name="monetary_gmv", dtype="numeric", unique_count=300, sample_values=[48.50, 210.00]),
        ColumnSchema(name="clv_90d_target", dtype="numeric", unique_count=250, sample_values=[0.0, 145.20]),
        ColumnSchema(name="days_since_prior_order", dtype="numeric", unique_count=30, sample_values=[7, 14, 30]),
    ]
    return DatasetProfile(
        dataset_name="olist_customer_rfm_clv_retention",
        row_count=450,
        column_count=len(cols),
        columns=cols,
    )


def _build_basket_funnel_profile(include_leakage: bool = False) -> DatasetProfile:
    cols = [
        ColumnSchema(name="session_id", dtype="identifier", unique_count=800, sample_values=["S1", "S2"]),
        ColumnSchema(name="customer_id", dtype="identifier", unique_count=500, sample_values=["C1", "C2"]),
        ColumnSchema(name="cart_token", dtype="identifier", unique_count=800, sample_values=["tok-1", "tok-2"]),
        ColumnSchema(name="product_id", dtype="identifier", unique_count=120, sample_values=["SKU-900", "SKU-901"]),
        ColumnSchema(name="aisle", dtype="categorical", unique_count=24, sample_values=["fresh_produce", "dairy"]),
        ColumnSchema(name="unit_price", dtype="numeric", unique_count=80, sample_values=[12.99, 34.50]),
        ColumnSchema(name="quantity", dtype="numeric", unique_count=10, sample_values=[1, 2, 4]),
        ColumnSchema(name="page_views", dtype="numeric", unique_count=35, sample_values=[5, 12, 20]),
        ColumnSchema(name="add_to_carts", dtype="numeric", unique_count=10, sample_values=[1, 2, 3]),
        ColumnSchema(name="order_status", dtype="categorical", unique_count=2, sample_values=["completed", "delivered"]),
        ColumnSchema(name="is_bot", dtype="numeric", unique_count=1, sample_values=[0, 0]),
    ]
    if include_leakage:
        cols.extend(
            [
                ColumnSchema(name="refund_amount", dtype="numeric", sample_values=[0.0, 34.50]),
                ColumnSchema(name="return_reason", dtype="categorical", sample_values=[None, "wrong_size"]),
                ColumnSchema(name="delivery_actual_date", dtype="datetime", sample_values=[None, "2025-03-04"]),
            ]
        )
    return DatasetProfile(
        dataset_name="instacart_hm_merchandising_basket_funnel",
        row_count=800,
        column_count=len(cols),
        columns=cols,
    )


def _build_ab_experiment_profile() -> DatasetProfile:
    cols = [
        ColumnSchema(name="user_id", dtype="identifier", unique_count=1000, sample_values=["U1", "U2"]),
        ColumnSchema(name="event_timestamp", dtype="datetime", unique_count=500, sample_values=["2025-03-01T10:00:00Z"]),
        ColumnSchema(name="experiment_group", dtype="categorical", unique_count=2, sample_values=["control", "treatment"]),
        ColumnSchema(name="variant", dtype="categorical", unique_count=2, sample_values=["A", "B"]),
        ColumnSchema(name="promo_code", dtype="categorical", unique_count=4, sample_values=["SPRING20", "NONE"]),
        ColumnSchema(name="discount", dtype="numeric", unique_count=10, sample_values=[0.0, 5.0]),
        ColumnSchema(name="pre_experiment_spend_cuped", dtype="numeric", unique_count=300, sample_values=[45.0, 120.0]),
        ColumnSchema(name="conversion_rate", dtype="numeric", unique_count=2, sample_values=[0, 1]),
    ]
    return DatasetProfile(
        dataset_name="checkout_ab_test_experiment_promotions",
        row_count=1000,
        column_count=len(cols),
        columns=cols,
    )


def test_detect_affinity_and_sub_domains() -> None:
    harness = EcommerceHarness()

    rfm_profile = _build_rfm_clv_profile()
    assert harness.detect_affinity(rfm_profile) >= 0.75
    assert harness.detect_sub_domain(rfm_profile) == "customer_retention_clv_and_rfm"

    basket_profile = _build_basket_funnel_profile()
    assert harness.detect_affinity(basket_profile) >= 0.80
    assert harness.detect_sub_domain(basket_profile) == "merchandising_basket_and_conversion_funnel"

    ab_profile = _build_ab_experiment_profile()
    assert harness.detect_affinity(ab_profile) >= 0.75
    assert harness.detect_sub_domain(ab_profile) == "experimentation_ab_testing_and_promotions"

    # Non-ecommerce banking dataset should score low
    banking_profile = DatasetProfile(
        dataset_name="retail_credit_default_bureau",
        row_count=100,
        column_count=4,
        columns=[
            ColumnSchema(name="loan_id", dtype="identifier"),
            ColumnSchema(name="fico", dtype="numeric"),
            ColumnSchema(name="days_past_due", dtype="numeric"),
            ColumnSchema(name="lgd", dtype="numeric"),
        ],
    )
    assert harness.detect_affinity(banking_profile) < 0.25


def test_field_guidance_separates_critical_from_post_checkout_leakage_and_tokens() -> None:
    harness = EcommerceHarness()
    profile = _build_basket_funnel_profile(include_leakage=True)

    critical, ignore = harness.get_field_guidance(profile)
    critical_matched = {col for fg in critical for col in fg.matched_columns}
    ignore_matched = {col for fg in ignore for col in fg.matched_columns}

    for col_name in ("customer_id", "session_id", "product_id", "unit_price", "quantity"):
        assert col_name in critical_matched

    for leaked in ("refund_amount", "return_reason", "delivery_actual_date", "cart_token", "is_bot"):
        assert leaked in ignore_matched
        assert leaked not in critical_matched

    cust_fg = next(fg for fg in critical if "customer_id" in fg.matched_columns)
    assert cust_fg.criticality == CriticalityLevel.MANDATORY
    assert "GroupKFold" in cust_fg.handling_instruction


def test_quality_gates_detect_refund_leakage_negative_price_srm_bot_and_cancelled_gmv() -> None:
    harness = EcommerceHarness()
    profile = _build_basket_funnel_profile(include_leakage=True)
    profile.columns.append(
        ColumnSchema(name="variant", dtype="categorical", unique_count=2, sample_values=["control", "treatment"])
    )

    sample_rows = [
        {
            "customer_id": "C1",
            "unit_price": -15.0,  # Negative price anomaly!
            "quantity": 0,  # Zero quantity anomaly!
            "order_status": "cancelled",  # Un-filtered cancelled order inflating GMV!
            "page_views": 2,
            "add_to_carts": 5,  # Funnel inversion!
            "is_bot": 1,  # Active scraper bot!
            "variant": "control",
        },
        *[
            {
                "customer_id": f"C{i}",
                "unit_price": 25.0,
                "quantity": 2,
                "order_status": "completed",
                "page_views": 10,
                "add_to_carts": 2,
                "is_bot": 0,
                "variant": "control" if i < 11 else "treatment",  # 10 control vs 1 treatment -> SRM skew!
            }
            for i in range(2, 13)
        ],
    ]

    results = {r.gate_id: r for r in harness.evaluate_quality_gates(profile, sample_rows=sample_rows)}

    # ECM-GATE-01: Post-checkout refund/return leakage blocker must fail
    assert results["ECM-GATE-01"].passed is False
    assert results["ECM-GATE-01"].severity == "blocker"
    assert set(results["ECM-GATE-01"].affected_columns) >= {"refund_amount", "return_reason", "delivery_actual_date"}

    # ECM-GATE-02: Negative/zero price & quantity blocker must fail
    assert results["ECM-GATE-02"].passed is False
    assert results["ECM-GATE-02"].severity == "blocker"
    assert set(results["ECM-GATE-02"].affected_columns) == {"unit_price", "quantity"}

    # ECM-GATE-03: Sample Ratio Mismatch (SRM) blocker must fail (10 control vs 1 treatment)
    assert results["ECM-GATE-03"].passed is False
    assert "variant" in results["ECM-GATE-03"].affected_columns

    # ECM-GATE-04: Cancelled order status & funnel inversion warning must fail
    assert results["ECM-GATE-04"].passed is False
    assert "order_status" in results["ECM-GATE-04"].affected_columns

    # ECM-GATE-05: Bot traffic / scraper flag warning must fail
    assert results["ECM-GATE-05"].passed is False
    assert "is_bot" in results["ECM-GATE-05"].affected_columns

    # ECM-GATE-06: Customer entity GroupKFold split gate passes when customer_id is present
    assert results["ECM-GATE-06"].passed is True
    assert "customer_id" in results["ECM-GATE-06"].affected_columns


def test_build_harness_payload_and_competition_insights() -> None:
    harness = EcommerceHarness()
    profile = _build_ab_experiment_profile()
    payload = harness.build_harness_payload(profile)

    assert payload.industry == IndustryType.ECOMMERCE
    assert payload.sub_domain == "experimentation_ab_testing_and_promotions"
    assert len(payload.analysis_angles) == 6
    assert len(payload.quality_gates) == 6
    assert len(payload.competition_insights) >= 4
    assert len(payload.step_by_step_workflow) >= 5

    sources_blob = " ".join(c.source_competition_or_benchmark + " " + c.winning_technique for c in payload.competition_insights)
    assert "H&M" in sources_blob
    assert "Instacart" in sources_blob
    assert "Olist" in sources_blob
    assert "CUPED" in sources_blob

    prompt = payload.system_prompt_directive
    assert "ECOMMERCE (experimentation_ab_testing_and_promotions)" in prompt
    assert "What Is Critical" in prompt
    assert "What To Ignore or Drop" in prompt


def test_fastapi_endpoints() -> None:
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["industry"] == "ecommerce"
    assert set(health_resp.json()["sub_domains"]) == set(SUB_DOMAINS)

    pb_resp = client.get("/playbooks")
    assert pb_resp.status_code == 200
    assert len(pb_resp.json()["playbooks"]) == 3
    assert len(pb_resp.json()["analysis_angles"]) == 6

    profile = _build_rfm_clv_profile()
    aff_resp = client.post("/detect-affinity", json=profile.model_dump())
    assert aff_resp.status_code == 200
    assert aff_resp.json()["industry"] == "ecommerce"
    assert aff_resp.json()["affinity_score"] >= 0.75
    assert aff_resp.json()["sub_domain"] == "customer_retention_clv_and_rfm"

    raw_rows = [
        {
            "customer_id": "CUST-1",
            "order_id": "ORD-1",
            "order_date": "2025-01-15",
            "product_id": "SKU-10",
            "unit_price": 49.99,
            "quantity": 2,
            "monetary_gmv": 99.98,
        },
        {
            "customer_id": "CUST-2",
            "order_id": "ORD-2",
            "order_date": "2025-01-16",
            "product_id": "SKU-20",
            "unit_price": 29.50,
            "quantity": 1,
            "monetary_gmv": 29.50,
        },
    ]
    profiled = profile_tabular_data("clean_ecommerce_orders", raw_rows)
    analyze_resp = client.post(
        "/analyze-profile",
        json={"profile": profiled.model_dump(), "sample_rows": raw_rows},
    )
    assert analyze_resp.status_code == 200
    data = analyze_resp.json()
    assert data["industry"] == "ecommerce"
    assert all(g["passed"] is True for g in data["gate_results"])
