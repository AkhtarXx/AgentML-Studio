"""Attach the round5_revalidation summary to supply_chain_validation.json."""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
VALIDATION_JSON = os.path.join(os.path.dirname(HERE), "supply_chain_validation.json")

SUMMARY = {
    "date": "2026-11-26",
    "agent": "supply-chain-agent-r5",
    "scope": "P0-2 no-fabrication invariant + value-sniffed amounts + natural-language header normalization + SCMS routing complement",
    "datasets_rerun": [
        "nasa_cmapss_fd001_train_raw",
        "nasa_cmapss_fd001_train_named",
        "scms_delivery_history",
        "dataco_smart_supply_chain",
        "olist_orders_items_merged",
    ],
    "headline": {
        "fabrication_gone": True,
        "fabrication_note": (
            "Raw anonymous C-MAPSS (col_1..col_26): zero matched columns claimed in what_is_critical / "
            "what_to_ignore; directive renders the honest '_(pattern match)_' no-column form. The old "
            "'(Matched: col_1, col_2, col_3)' fabrication is eliminated on every rerun dataset "
            "(primary and supply_chain-secondary payloads)."
        ),
        "integrator_note": (
            "Fabrication root cause was the supply-chain harness's own get_field_guidance fallback "
            "(fixed here); the base renderer (libs/harness_core/base_harness.py _compile_system_prompt) "
            "is faithful and already had the honest '_(pattern match)_' form. The IDENTICAL "
            "first-3-columns fallback still exists in "
            "services/timeseries_harness/harness.py (matched_columns=[c.name for c in "
            "profile.columns[:3]] under pattern (timestamp|entity_id|target_series)) - timeseries "
            "harness owner should apply the same fix; a base-renderer guard dropping matched_columns "
            "entries not present in profile.columns would make the bug class unrepresentable."
        ),
        "scms_routing_fixed": True,
        "scms_routing_note": (
            "USAID SCMS routes supply_chain conf 1.00 (sub-domain logistics_otif_and_supplier_lead_time) "
            "vs accounting 0.60. Router signal: combo:shipment_logistics_context(delivery,freight,"
            "scheduled_delivery,shipment,shipment_mode); harness affinity 1.0 via normalized "
            "shipment/freight/delivery headers complements it. The hostile accounting GL/voucher blocker "
            "gate no longer runs; SC gates evaluate instead."
        ),
        "dataco_otif_fires": True,
        "dataco_otif_note": (
            "DataCo stays ecommerce 1.00 primary (defensible dual-nature) but supply_chain 1.00 is now a "
            "SECONDARY perspective, so the SC harness runs on it: SC_FINDING_15 fires on the "
            "real-vs-scheduled duration pair (57.88% late on the 10,000-row strided findings sample vs "
            "GT 58.10% on all 100,000 rows; mean real 3.71d vs scheduled 3.18d) including the "
            "Late_delivery_risk flag consistency audit (0 flagged-but-on-time, 143 unflagged-but-late "
            "on 10k rows; GT 0/1462 on 100k), and SC_FINDING_16 surfaces the 18.07% negative 'Benefit "
            "per order' rows (GT 18.65% on 100k)."
        ),
        "scms_otif_fires": True,
        "scms_otif_note": (
            "SC_FINDING_03 now fires on SCMS milestone dates (Scheduled Delivery Date vs Delivered to "
            "Client Date): on-time 61.91% with 1,354 early and 612 late misses (MABD 1-day window) on "
            "the orchestrator's 5,162-row strided findings sample (measured late share 11.86% vs GT "
            "11.49% on all 10,324 rows; early 26.23% vs GT 27.26%). SC_FINDING_16 catches the 4,126-row "
            "mixed-type 'Freight Cost (USD)' strings ('Freight Included in Commodity Cost', 40.55% of "
            "rows) and duplicate (vendor, PO / SO #, line value) groups. SC_GATE_02 blocker is a TRUE "
            "positive: 5 rows have Delivered-to-Client dates BEFORE the PO-sent date (retroactive PO "
            "inversions, e.g. PO 11/12/07 vs delivered 24-Jan-07)."
        ),
        "value_sniffing_verified": True,
        "value_sniffing_note": (
            "Olist (no monetary name token): 'freight_value' resolved by VALUE SNIFFING "
            "(cent-quantized, currency-scale) and Benford first-digit audit fires with the sniffing basis "
            "reported in the finding; unit + swarm tests pin the Dallas-style chksubtot duplicate/Benford "
            "path (duplicate groups counted, n>=100 reliability guard, honest basis reporting)."
        ),
    },
    "before_after": [
        {
            "dataset": "nasa_cmapss_fd001_train_raw",
            "before": {
                "routed": "supply_chain 0.339 (carried by 'cmapss' name hint only)",
                "guidance": "FABRICATED: directive claimed col_1,col_2,col_3 matched (sku_id|warehouse_id|on_hand_inventory|lead_time)",
                "findings": "entropy flatlines only",
            },
            "after": {
                "routed": "supply_chain 0.339 (unchanged - anonymous telemetry still needs the name hint, honest)",
                "guidance": "NO matched columns claimed; honest '_(pattern match)_' no-column form; invariant test added",
                "findings": "unchanged (flatlines + schema readiness)",
            },
        },
        {
            "dataset": "nasa_cmapss_fd001_train_named",
            "before": {"routed": "supply_chain 1.00", "findings": "SC_FINDING_04 RUL cap 3659 cycles + GroupKFold checklist"},
            "after": {"routed": "supply_chain 1.00", "findings": "identical (5/5 behaviors preserved)"},
        },
        {
            "dataset": "scms_delivery_history",
            "before": {
                "routed": "accounting 0.60 (vendor x3) - MISROUTE",
                "gates": "blocker missing_gl_or_voucher_id (hostile GL/voucher demand on shipment data)",
                "findings": "zero supply-chain findings; 11.49% late / 27.26% early invisible; 4,126 mixed freight rows invisible",
            },
            "after": {
                "routed": "supply_chain 1.00 vs accounting 0.60",
                "gates": "SC gates only; SC_GATE_02 blocker on 5 genuine delivered-before-PO-sent inversions; UoM gate silent on numeric pack-size column",
                "findings": "SC_FINDING_03 OTIF 61.91% on-time (1,354 early / 612 late vs Scheduled Delivery Date, on the 5,162-row strided sample); SC_FINDING_16 mixed freight 40.55% + duplicate doc/amount groups",
            },
        },
        {
            "dataset": "dataco_smart_supply_chain",
            "before": {
                "routed": "ecommerce 1.00, NO supply_chain secondary",
                "findings": "zero OTIF/late-delivery angles; 18.65% loss orders invisible; leakage trio unflagged",
            },
            "after": {
                "routed": "ecommerce 1.00 primary + supply_chain 1.00 secondary (dual-nature multi-perspective)",
                "findings": "SC_FINDING_15 duration-pair OTIF 57.88% late + flag consistency; SC_FINDING_16 18.07% negative Benefit per order; SC_FINDING_17 Benford MAD 0.01644 (marginal, near the 0.015 threshold)",
            },
        },
        {
            "dataset": "olist_orders_items_merged",
            "before": {
                "routed": "ecommerce 1.00, secondary timeseries only",
                "findings": "no supply-chain perspective",
            },
            "after": {
                "routed": "ecommerce 1.00 primary + supply_chain/timeseries secondary (dual-nature)",
                "findings": "value-sniffed freight_value Benford advisory (basis reported honestly); ragged-sensor framing correctly suppressed on the order timestamp stream",
            },
        },
    ],
    "behavior_recall": {
        "before": "13/25 (52%)",
        "after": "19/25 (76%)",
        "breakdown": {
            "nasa_cmapss_fd001_train_raw": "2/5 (routing + flatlines; GroupKFold grouping, RUL quantification, and sub-domain stay uncaught on anonymous col_N telemetry - by design, the nameless columns cannot be identified as entity keys)",
            "nasa_cmapss_fd001_train_named": "5/5 (unchanged)",
            "dataco_smart_supply_chain": "5/6 (routing, canceled-GMV, OTIF duration angle, Late_delivery_risk leakage flagged via the F15 consistency audit, 18.07% loss orders; encoding/mojibake hygiene still uncaught - a shared profiler/runner concern owned by core)",
            "olist_orders_items_merged": "4/5 (unchanged catches; seller SLA shipping_limit_date still unreferenced by any finding)",
            "scms_delivery_history": "3/4 (routing, on-time analysis, mixed-type freight; UTF-8 BOM in header still unflagged - normalization strips it for matching but no hygiene finding reports it)",
        },
    },
    "verification": {
        "tests": "python -m pytest -p no:cacheprovider -q tests/test_swarm_supply_chain.py services/supply_chain_harness",
        "new_tests": [
            "test_no_fabrication_on_anonymous_col_n_schema (P0-2 invariant: no matched columns on col_N schemas, honest directive form, no value-sniff on all-numeric telemetry)",
            "test_named_cmapss_schema_still_matches_real_columns_honestly (positive control)",
            "scms_style_shipment_delivery_history + dataco_style_late_delivery_shipping_panel swarm fixtures (23 datasets total)",
            "test_norm_header_maps_natural_language_headers_to_snake_case",
            "test_natural_language_headers_drive_affinity_and_guidance",
            "test_value_sniffed_amount_duplicate_and_benford_on_anonymous_register (Dallas chksubtot path)",
            "test_duplicate_payment_groups_detected_with_sniffed_amount",
            "test_no_fabrication_invariant_on_anonymous_schema (harness-level)",
        ],
    },
}

with open(VALIDATION_JSON, encoding="utf-8") as f:
    validation = json.load(f)

block = validation.setdefault("round5_revalidation", {})
block["summary"] = SUMMARY

with open(VALIDATION_JSON, "w", encoding="utf-8") as f:
    json.dump(validation, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("summary attached ->", VALIDATION_JSON)
