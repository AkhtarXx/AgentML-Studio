"""Comprehensive pytest suite for the Supply Chain, Logistics & Manufacturing Harness."""

from __future__ import annotations

from fastapi.testclient import TestClient

from libs.harness_core.models import CriticalityLevel, IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.supply_chain_harness.app import app
from services.supply_chain_harness.harness import SupplyChainHarness

client = TestClient(app)


def _build_inventory_replenishment_rows() -> list[dict]:
    return [
        {
            "erp_print_seq": 1001,
            "sku_id": "SKU_A100",
            "warehouse_id": "DC_WEST_01",
            "on_hand_inventory": 120.0,
            "safety_stock": 45.0,
            "reorder_point": 90.0,
            "demand": 30.0,
            "order_qty": 10.0,
            "lead_time_days": 7.0,
            "uom": "EA",
        },
        {
            "erp_print_seq": 1002,
            "sku_id": "SKU_A100",
            "warehouse_id": "DC_WEST_01",
            "on_hand_inventory": 0.0,  # Stockout demand censorship!
            "safety_stock": 45.0,
            "reorder_point": 90.0,
            "demand": 32.0,
            "order_qty": 260.0,  # Huge Bullwhip order spike!
            "lead_time_days": 9.0,
            "uom": "CASE",  # Heterogeneous UoM!
        },
        {
            "erp_print_seq": 1003,
            "sku_id": "SKU_A100",
            "warehouse_id": "DC_WEST_01",
            "on_hand_inventory": 85.0,
            "safety_stock": 45.0,
            "reorder_point": 90.0,
            "demand": 28.0,
            "order_qty": 0.0,
            "lead_time_days": 6.0,
            "uom": "EA",
        },
    ]


def _build_logistics_otif_rows() -> list[dict]:
    return [
        {
            "shipment_id": "SHP_9001",
            "supplier_id": "SUP_22",
            "carrier_id": "CAR_FAST",
            "po_id": "PO_501",
            "ordered_qty": 500,
            "delivered_qty": 500,
            "lead_time_days": 5.0,
            "transit_time": 3.0,
            "otif": 1,
            "on_time": 1,
            "in_full": 1,
            "freight_cost": 420.0,
        },
        {
            "shipment_id": "SHP_9002",
            "supplier_id": "SUP_22",
            "carrier_id": "CAR_FAST",
            "po_id": "PO_502",
            "ordered_qty": 500,
            "delivered_qty": 410,
            "lead_time_days": 14.0,
            "transit_time": 8.0,
            "otif": 0,
            "on_time": 0,
            "in_full": 0,
            "freight_cost": 690.0,
        },
    ]


def _build_manufacturing_predictive_maintenance_rows() -> list[dict]:
    return [
        {
            "unit_id": "ENG_01",
            "machine_id": "CNC_LINE_3",
            "station_id": "ST_14",
            "cycle": 1,
            "rul": 140,
            "oee": 0.88,
            "tool_wear": 12.4,
            "torque": 42.1,
            "post_inspection_scrap": "NONE",
            "failure": 0,
        },
        {
            "unit_id": "ENG_01",
            "machine_id": "CNC_LINE_3",
            "station_id": "ST_14",
            "cycle": 2,
            "rul": 139,
            "oee": 0.74,
            "tool_wear": 88.7,
            "torque": 61.5,
            "post_inspection_scrap": "SCRAP_CRACK_09",
            "failure": 1,
        },
    ]


def test_inventory_replenishment_affinity_and_subdomain() -> None:
    harness = SupplyChainHarness()
    rows = _build_inventory_replenishment_rows()
    profile = profile_tabular_data("dc_inventory_replenishment", rows)

    affinity = harness.detect_affinity(profile)
    assert affinity >= 0.70
    assert harness.detect_sub_domain(profile) == "inventory_optimization_and_replenishment"

    payload = harness.build_harness_payload(profile, sample_rows=rows)
    assert payload.industry == IndustryType.SUPPLY_CHAIN
    assert payload.sub_domain == "inventory_optimization_and_replenishment"
    assert len(payload.analysis_angles) == 6
    assert len(payload.quality_gates) == 6
    assert len(payload.competition_insights) == 3
    assert "ABC-XYZ" in payload.system_prompt_directive
    assert "Bosch" in payload.system_prompt_directive
    assert "C-MAPSS" in payload.system_prompt_directive


def test_logistics_otif_subdomain() -> None:
    harness = SupplyChainHarness()
    rows = _build_logistics_otif_rows()
    profile = profile_tabular_data("supplier_otif_shipment_lanes", rows)

    assert harness.detect_affinity(profile) >= 0.70
    assert harness.detect_sub_domain(profile) == "logistics_otif_and_supplier_lead_time"


def test_manufacturing_oee_and_predictive_maintenance_subdomain() -> None:
    harness = SupplyChainHarness()
    rows = _build_manufacturing_predictive_maintenance_rows()
    profile = profile_tabular_data("bosch_cmapss_manufacturing_rul", rows)

    assert harness.detect_affinity(profile) >= 0.70
    assert harness.detect_sub_domain(profile) == "manufacturing_quality_oee_and_predictive_maintenance"


def test_field_guidance_critical_vs_ignore() -> None:
    harness = SupplyChainHarness()
    rows = _build_inventory_replenishment_rows()
    rows[0]["post_inspection_scrap"] = "PASS"
    rows[1]["post_inspection_scrap"] = "FAIL_BURR"
    rows[2]["post_inspection_scrap"] = "PASS"
    profile = profile_tabular_data("sc_guidance_check", rows)

    critical, ignore = harness.get_field_guidance(profile)
    critical_cols = {c for fg in critical for c in fg.matched_columns}
    ignore_cols = {c for fg in ignore for c in fg.matched_columns}

    assert "sku_id" in critical_cols
    assert "warehouse_id" in critical_cols
    assert "on_hand_inventory" in critical_cols
    assert "lead_time_days" in critical_cols

    assert "erp_print_seq" in ignore_cols
    assert "post_inspection_scrap" in ignore_cols
    assert "demand" in ignore_cols  # Flagged for unadjusted stockout censorship warning in ignore
    assert all(fg.criticality == CriticalityLevel.IGNORE_OR_DROP for fg in ignore)


def test_quality_gates_stockout_censorship_uom_and_bullwhip() -> None:
    harness = SupplyChainHarness()
    rows = _build_inventory_replenishment_rows()
    profile = profile_tabular_data("inventory_gates_check", rows)

    gate_map = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}

    # 1. Stockout Demand Censorship gate fails because row 2 has on_hand_inventory == 0.0
    assert gate_map["SC_GATE_01_STOCKOUT_DEMAND_CENSORSHIP"].passed is False
    assert "on_hand_inventory" in gate_map["SC_GATE_01_STOCKOUT_DEMAND_CENSORSHIP"].affected_columns

    # 2. UoM heterogeneity gate fails because uom has both 'EA' and 'CASE'
    assert gate_map["SC_GATE_04_BOM_UOM_MISMATCH"].passed is False
    assert "uom" in gate_map["SC_GATE_04_BOM_UOM_MISMATCH"].affected_columns

    # 3. Bullwhip order variance > demand variance gate fails because order_qty spikes [10, 260, 0] vs demand [30, 32, 28]
    assert gate_map["SC_GATE_05_BULLWHIP_VARIANCE_AMPLIFICATION"].passed is False


def test_quality_gates_negative_inventory_leakage_and_group_kfold() -> None:
    harness = SupplyChainHarness()
    rows = _build_manufacturing_predictive_maintenance_rows()
    rows[0]["lead_time_days"] = -3.0
    rows[1]["lead_time_days"] = 5.0
    profile = profile_tabular_data(
        "broken_manufacturing_dataset",
        rows,
        metadata={"cv_strategy": "random_kfold", "shuffle": True},
    )

    gate_map = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}

    # Negative lead time blocker
    assert gate_map["SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME"].passed is False
    assert "lead_time_days" in gate_map["SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME"].affected_columns

    # Post-inspection scrap leakage blocker
    assert gate_map["SC_GATE_03_POST_FAILURE_SCRAP_LEAKAGE"].passed is False
    assert "post_inspection_scrap" in gate_map["SC_GATE_03_POST_FAILURE_SCRAP_LEAKAGE"].affected_columns

    # Run-to-failure unit/machine GroupKFold enforcement blocker
    assert gate_map["SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD"].passed is False
    assert "unit_id" in gate_map["SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD"].affected_columns


def test_fastapi_endpoints() -> None:
    # 1. GET /health
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"
    assert health_resp.json()["industry"] == "supply_chain"

    # 2. GET /playbooks
    pb_resp = client.get("/playbooks")
    assert pb_resp.status_code == 200
    pb_json = pb_resp.json()
    assert "inventory_optimization_and_replenishment" in pb_json["sub_domains"]
    assert "logistics_otif_and_supplier_lead_time" in pb_json["sub_domains"]
    assert "manufacturing_quality_oee_and_predictive_maintenance" in pb_json["sub_domains"]
    assert len(pb_json["analysis_angles"]) == 6

    # 3. POST /detect-affinity
    rows = _build_inventory_replenishment_rows()
    profile = profile_tabular_data("dc_replenishment", rows)
    aff_resp = client.post("/detect-affinity", json=profile.model_dump())
    assert aff_resp.status_code == 200
    assert aff_resp.json()["industry"] == "supply_chain"
    assert aff_resp.json()["affinity"] >= 0.70

    # 4. POST /analyze-profile
    analyze_resp = client.post(
        "/analyze-profile",
        json={"profile": profile.model_dump(), "sample_rows": rows},
    )
    assert analyze_resp.status_code == 200
    payload_json = analyze_resp.json()
    assert payload_json["industry"] == "supply_chain"
    assert payload_json["sub_domain"] == "inventory_optimization_and_replenishment"
    assert "AI Agent Data Analysis Harness Directive: SUPPLY_CHAIN" in payload_json["system_prompt_directive"]


# ---------------------------------------------------------------------------
# Round 5 (real-data fixes): header normalization, value-sniffed amounts,
# duplicate + Benford scans, and the P0-2 no-fabrication invariant.
# ---------------------------------------------------------------------------
def test_norm_header_maps_natural_language_headers_to_snake_case() -> None:
    from services.supply_chain_harness.harness import _norm_header

    assert _norm_header("Days for shipping (real)") == "days_for_shipping_real"
    assert _norm_header("Days for shipment (scheduled)") == "days_for_shipment_scheduled"
    assert _norm_header("Shipment Mode") == "shipment_mode"
    assert _norm_header("Scheduled Delivery Date") == "scheduled_delivery_date"
    assert _norm_header("Delivered to Client Date") == "delivered_to_client_date"
    assert _norm_header("Freight Cost (USD)") == "freight_cost_usd"
    assert _norm_header("PO / SO #") == "po_so"
    assert _norm_header("Vendor INCO Term") == "vendor_inco_term"
    assert _norm_header("Late_delivery_risk") == "late_delivery_risk"
    assert _norm_header("\ufeffid") == "id"  # UTF-8 BOM stripped
    assert _norm_header("lead_time_days") == "lead_time_days"  # idempotent


def test_natural_language_headers_drive_affinity_and_guidance() -> None:
    """'Shipment Mode' / 'Scheduled Delivery Date' must score like snake_case."""
    harness = SupplyChainHarness()
    rows = [
        {
            "Shipment Mode": "Air",
            "Scheduled Delivery Date": "06/10/2026",
            "Delivered to Client Date": "06/15/2026",
            "Vendor": "WORLD_MED_SUPPLY",
            "PO / SO #": f"SO-{2000 + i}",
            "Freight Cost (USD)": 100.25 + i,
            "Line Item Value": 1500.50 + i,
        }
        for i in range(10)
    ]
    profile = profile_tabular_data("shipment_delivery_history", rows)

    # Before Round 5 these natural-language headers scored ZERO supply-chain
    # affinity; the shipment/freight/delivery vocabulary must now carry them.
    assert harness.detect_affinity(profile) >= 0.80
    assert harness.detect_sub_domain(profile) == "logistics_otif_and_supplier_lead_time"

    critical, _ignore = harness.get_field_guidance(profile)
    crit_cols = {c for fg in critical for c in fg.matched_columns}
    assert "Scheduled Delivery Date" in crit_cols  # matched via normalization
    # Guidance lists ORIGINAL column names present in the dataset, never
    # normalized inventions.
    ds_cols = {k for r in rows for k in r}
    assert crit_cols <= ds_cols


def test_value_sniffed_amount_duplicate_and_benford_on_anonymous_register() -> None:
    """Dallas-style `chksubtot`: no monetary name token, but a real amount column.

    The amount column must be resolved by VALUE SNIFFING (reported honestly),
    duplicate (vendor, invoice, amount) groups must be counted, and a
    fabricated-9s Benford violation must fire on the sniffed column.
    """
    import random

    random.seed(11)
    harness = SupplyChainHarness()
    rows = []
    # 80 invoices paid twice with identical amounts -> 80 duplicate payment
    # groups; 40 additional rows fabricate amounts with leading digit 9.
    for i in range(80):
        a = round(random.uniform(20, 8000), 2)
        for _ in range(2):
            rows.append(
                {
                    "invoicenumber": f"INV-{i:04d}",
                    "vendor": f"V{i % 7:02d}",
                    "chksubtot": a,
                    "chkdate": f"{1 + i % 12}/15/2026",
                    "fy": 2019 + (i % 3),
                    "fiscalmonth": 1 + (i % 12),
                    "deptname": f"WATER{i % 5:02d}",
                    "objectcode": f"{5100 + i % 9:04d}",
                }
            )
    for i in range(40):
        fake = round(9_000 + random.uniform(0, 999), 2)  # leading digit 9
        rows.append(
            {
                "invoicenumber": f"INV-{100 + i:04d}",
                "vendor": f"V{i % 5:02d}",
                "chksubtot": fake,
                "chkdate": f"{1 + i % 12}/20/2026",
                "fy": 2026,
                "fiscalmonth": 1 + (i % 12),
                "deptname": f"WATER{i % 5:02d}",
                "objectcode": f"{5100 + i % 9:04d}",
            }
        )
    profile = profile_tabular_data("anonymous_city_checkbook_register", rows)
    payload = harness.build_harness_payload(profile, sample_rows=rows)
    findings = {f.finding_id: f for f in payload.real_data_findings}

    amt = findings["SC_FINDING_16_AMOUNT_INTEGRITY_AND_DUPLICATES"]
    assert amt.metric_value["amount_column"] == "chksubtot"
    assert amt.metric_value["amount_resolution_basis"] == "value_sniffed_distribution"
    sniff = amt.metric_value["sniffing_evidence"]
    assert sniff["basis"] == "value_sniffed_distribution"
    assert sniff["cent_quantized_share"] >= 0.99
    assert "value sniffing" in amt.interpretation.lower()
    assert amt.metric_value["duplicate_group_count"] == 80
    assert amt.metric_value["duplicate_rows"] == 160
    assert amt.metric_value["duplicate_row_share_pct"] == 80.0
    assert amt.metric_value["document_key_column"] == "invoicenumber"

    # Benford fires on the sniffed column: 40 fabricated 9xxx amounts on top of
    # 160 natural amounts grossly violate the first-digit distribution.
    benford = findings["SC_FINDING_17_BENFORD_FIRST_DIGIT_AUDIT"]
    assert benford.metric_value["amount_column"] == "chksubtot"
    assert benford.metric_value["amount_resolution_basis"] == "value_sniffed_distribution"
    assert benford.metric_value["benford_mad"] > 0.015
    assert benford.metric_value["n_digits"] >= 100  # reliability guard satisfied
    assert "value-sniffed" in benford.interpretation.lower()  # basis reported honestly


def test_duplicate_payment_groups_detected_with_sniffed_amount() -> None:
    """Same (vendor, invoice, chksubtot) twice -> duplicate exposure finding."""
    harness = SupplyChainHarness()
    rows = []
    base = [1200.50, 98.75, 4550.00, 760.20, 320.10, 55.99, 1999.99, 88.88, 460.00, 12.34]
    for i, a in enumerate(base):
        for _ in range(2):  # each paid twice - duplicate payment groups
            rows.append(
                {
                    "invoicenumber": f"INV-900{i}",
                    "vendor": f"V{i}",
                    "chksubtot": a,
                    "chkdate": "1/15/2026",
                    "fy": 2026,
                    "fiscalmonth": 1,
                    "deptname": "WATER01",
                    "objectcode": "5101",
                }
            )
    profile = profile_tabular_data("anonymous_city_checkbook_register", rows)
    payload = harness.build_harness_payload(profile, sample_rows=rows)
    findings = {f.finding_id: f for f in payload.real_data_findings}
    amt = findings["SC_FINDING_16_AMOUNT_INTEGRITY_AND_DUPLICATES"]
    assert amt.metric_value["duplicate_group_count"] == 10
    assert amt.metric_value["duplicate_rows"] == 20
    assert amt.metric_value["duplicate_row_share_pct"] == 100.0
    assert amt.metric_value["duplicate_value_exposure"] == round(sum(base), 2)
    assert amt.metric_value["vendor_key_column"] == "vendor"
    assert amt.severity == "warning"
    # No Benford verdict below the n>=100 digit-test reliability guard.
    assert "SC_FINDING_17_BENFORD_FIRST_DIGIT_AUDIT" not in findings


def test_no_fabrication_invariant_on_anonymous_schema() -> None:
    """P0-2: matched_columns must never list columns the pattern did not match."""
    harness = SupplyChainHarness()
    rows = [{f"col_{i}": float(j * 7 + i) for i in range(1, 11)} for j in range(12)]
    profile = profile_tabular_data("anonymous_telemetry", rows)
    critical, ignore = harness.get_field_guidance(profile)
    for fg in (*critical, *ignore):
        assert fg.matched_columns == []
    payload = harness.build_harness_payload(profile, sample_rows=rows)
    assert "Matched: `col_1`" not in payload.system_prompt_directive
    assert "_(pattern match)_" in payload.system_prompt_directive
    # Anonymous all-numeric telemetry has no entity/date context -> the value
    # sniffer must stay silent rather than inventing an amount column.
    ids = {f.finding_id for f in payload.real_data_findings}
    assert "SC_FINDING_16_AMOUNT_INTEGRITY_AND_DUPLICATES" not in ids
    assert "SC_FINDING_17_BENFORD_FIRST_DIGIT_AUDIT" not in ids
