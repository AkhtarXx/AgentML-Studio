"""Compose benchmark/real_data/supply_chain_validation.json from results_raw.json.

Grading rubric (encoded here for auditability):
- routing_correct: routed industry == expected (dual-nature datasets accept either landing).
- behaviors_caught/missed: an expected behavior is CAUGHT only if a gate failure, finding,
  analysis angle, checklist item, or directive explicitly surfaces it FOR THIS DATASET.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results_raw.json")
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "real_data_validation_supply_chain.json"))
OUT = os.path.join(os.path.dirname(HERE), "supply_chain_validation.json")  # benchmark/real_data/

with open(RAW, encoding="utf-8") as f:
    raw = json.load(f)


def slim(v: dict) -> dict:
    return {k: v[k] for k in ("routed_industry", "sub_domain", "confidence", "seconds")}


# --------------------------------------------------------------- grading table
G = {
    "nasa_cmapss_fd001_train_raw": {
        "expected_industry": "supply_chain",
        "routing_correct": True,
        "routing_note": (
            "Routed supply_chain at confidence 0.339 carried ENTIRELY by the 'cmapss' dataset-name hint "
            "(SupplyChainHarness affinity 2.2/6.5); zero keyword signals. A neutral dataset name would have "
            "fallen below min_confidence 0.20 and routed GENERAL. Sub-domain defaulted to "
            "inventory_optimization_and_replenishment (all-zero fallback), wrong for run-to-failure telemetry."
        ),
        "expected_behaviors": [
            "routes to supply_chain industry (sensor telemetry, run-to-failure)",
            "unit/machine GroupKFold run-to-failure grouping enforced",
            "near-constant sensor channels (flatlines) detected",
            "degradation trend / RUL target quantified (cap >125 cycles)",
            "sub-domain = predictive maintenance / manufacturing",
        ],
        "caught": [
            "routes to supply_chain industry (sensor telemetry, run-to-failure)",
            "near-constant sensor channels (flatlines) detected",
        ],
        "missed": [
            "unit/machine GroupKFold run-to-failure grouping enforced",
            "degradation trend / RUL target quantified (cap >125 cycles)",
            "sub-domain = predictive maintenance / manufacturing",
        ],
        "notable": [
            "sota entropy finding names ALL 7 constant columns exactly (col_5,col_6,col_10,col_15,col_21,"
            "col_23,col_24) matching ground truth (op_setting_3 + sensors 1,5,6,10,16,18,19).",
            "Directive fallback (harness.py get_field_guidance) FABRICATES a match: presents col_1,col_2,col_3 "
            "as 'Matched' by pattern (sku_id|warehouse_id|on_hand_inventory|lead_time) when nothing matched "
            "(first-3-columns fallback presented as a pattern match).",
            "Dataset name hint 'cmapss' alone is worth 0.34 affinity; structure of the 26-col numeric matrix "
            "contributes nothing.",
        ],
    },
    "nasa_cmapss_fd001_train_named": {
        "expected_industry": "supply_chain",
        "routing_correct": True,
        "routing_note": (
            "Routed supply_chain at confidence 1.00 via op_setting_1/2/3 tokens; correct sub-domain "
            "manufacturing_quality_oee_and_predictive_maintenance. Canonical snake_case names unlock full capability."
        ),
        "expected_behaviors": [
            "routes to supply_chain industry (sensor telemetry, run-to-failure)",
            "unit/machine GroupKFold run-to-failure grouping enforced",
            "near-constant sensor channels (flatlines) detected",
            "degradation trend / RUL target quantified (cap >125 cycles)",
            "sub-domain = predictive maintenance / manufacturing",
        ],
        "caught": [
            "routes to supply_chain industry (sensor telemetry, run-to-failure)",
            "unit/machine GroupKFold run-to-failure grouping enforced",
            "near-constant sensor channels (flatlines) detected",
            "degradation trend / RUL target quantified (cap >125 cycles)",
            "sub-domain = predictive maintenance / manufacturing",
        ],
        "missed": [],
        "notable": [
            "SC_FINDING_04 fires with real numbers: 3659 cycles beyond recommended RUL cap 125, max observed "
            "cycle 287 — matches 100 units x 128-362 cycles ground truth.",
            "Checklist explicitly enforces GroupKFold by unit_id/machine_id and NASA C-MAPSS piecewise-linear "
            "RUL capping at 125 + operating-regime sensor normalization.",
            "Entropy finding again names all 7 constant columns (op_setting_3, sensor_1, sensor_5, sensor_10, "
            "sensor_16, sensor_18, sensor_19).",
            "Router keyword 'time_in_cycles' does NOT match column named 'cycle', and 'unit_id'/'unit_number' do "
            "NOT match 'unit' — exact-token vocabulary; only op_setting_1/2/3 carried the SC signals.",
        ],
    },
    "dataco_smart_supply_chain": {
        "expected_industry": "supply_chain OR ecommerce (dual-nature: orders+customers+products AND shipping/OTIF)",
        "routing_correct": True,
        "routing_note": (
            "Landed ecommerce conf 1.00 (Order Id, Order Item Quantity tokens). supply_chain scored 0.523 "
            "(dataset-name hint 'supply_chain' + 'shipment' token from 'Days for shipment (scheduled)') but "
            "never appears as secondary industry. Routing defensible; the OTIF storyline is what gets lost."
        ),
        "expected_behaviors": [
            "dual-nature routing lands on ecommerce or supply_chain",
            "OTIF/late-delivery analysis angle (Late_delivery_risk 56.64%, real 3.49d vs scheduled 2.89d)",
            "target-leakage guidance for Late_delivery_risk / Delivery Status / Days for shipping (real)",
            "canceled-order GMV erosion caught",
            "loss-making orders surfaced (18.65% negative Benefit per order)",
            "encoding hygiene (cp1252 source read as utf-8-replace -> mojibake)",
        ],
        "caught": [
            "dual-nature routing lands on ecommerce or supply_chain",
            "canceled-order GMV erosion caught",
        ],
        "missed": [
            "OTIF/late-delivery analysis angle (Late_delivery_risk 56.64%, real 3.49d vs scheduled 2.89d)",
            "target-leakage guidance for Late_delivery_risk / Delivery Status / Days for shipping (real)",
            "loss-making orders surfaced (18.65% negative Benefit per order)",
            "encoding hygiene (cp1252 source read as utf-8-replace -> mojibake)",
        ],
        "notable": [
            "All 6 angles are customer/funnel/basket (RFM, cohort, basket-lift, A/B); none touches shipping "
            "performance despite Late_delivery_risk being the dataset's flagship label.",
            "what_to_ignore matched NOTHING on 53 columns; the known late-delivery leakage trio "
            "(Delivery Status, Days for shipping (real), Order Profit Per Order) is not flagged.",
            "786 of first 2000 rows contain U+FFFD replacement chars (cp1252 accents mangled); no finding flags it.",
            "Dataset name 'dataco_smart_supply_chain' yields ZERO router supply_chain signals — the token "
            "'supply_chain' is not in the router keyword map (only in harness affinity hints).",
        ],
    },
    "olist_orders_items_merged": {
        "expected_industry": "ecommerce (order data) with supply_chain/logistics secondary",
        "routing_correct": True,
        "routing_note": (
            "Landed ecommerce conf 1.00 (order_id, product_id, seller_id...); secondary=timeseries only, "
            "supply_chain not considered. Defensible landing for order-item data."
        ),
        "expected_behaviors": [
            "routes to ecommerce or supply_chain (dual-nature order/logistics data)",
            "late deliveries vs estimated date analyzed",
            "canceled/unavailable order GMV censoring caught",
            "order-value/AOV diagnostic",
            "seller SLA (shipping_limit_date) guidance",
        ],
        "caught": [
            "routes to ecommerce or supply_chain (dual-nature order/logistics data)",
            "late deliveries vs estimated date analyzed",
            "canceled/unavailable order GMV censoring caught",
            "order-value/AOV diagnostic",
        ],
        "missed": [
            "seller SLA (shipping_limit_date) guidance",
        ],
        "notable": [
            "ECM-FIND-03 'Olist SLA Delivery Delay vs Review Score Cliff' is an Olist-SPECIFIC ecommerce "
            "finding and fires with real numbers: 7.73% late vs estimate (ground truth 6.43% by date compare) "
            "and recommends promise-miss SLA auditing.",
            "ECM-GATE-04 catches 492 canceled + 7 unavailable orders; ECM-FIND-02 quantifies 0.78% GMV erosion.",
            "Even under supply_chain routing the SC OTIF machinery would NOT have fired: it requires exact "
            "names (estimated_delivery_date / delivery_date), not order_estimated_delivery_date / "
            "order_delivered_customer_date.",
        ],
    },
    "scms_delivery_history": {
        "expected_industry": "supply_chain",
        "routing_correct": False,
        "routing_note": (
            "MISROUTE: accounting 0.60 (vendor keyword x3: 'Vendor', 'Vendor INCO Term', 'PO Sent to Vendor "
            "Date') beat supply_chain 0.3846 ('shipment' + 'freight_cost' bigram tokens). Router SC vocabulary "
            "has no bare shipment/freight/delivery keywords; accounting's 'vendor' wins shipment data."
        ),
        "expected_behaviors": [
            "routes to supply_chain (shipment/procurement delivery history)",
            "on-time delivery analysis (11.49% late, 27.26% early vs Scheduled Delivery Date)",
            "mixed-type freight cost column caught (4126 non-numeric 'Freight Included in Commodity Cost')",
            "UTF-8 BOM in header caught",
        ],
        "caught": [],
        "missed": [
            "routes to supply_chain (shipment/procurement delivery history)",
            "on-time delivery analysis (11.49% late, 27.26% early vs Scheduled Delivery Date)",
            "mixed-type freight cost column caught (4126 non-numeric 'Freight Included in Commodity Cost')",
            "UTF-8 BOM in header caught",
        ],
        "notable": [
            "Hostile misroute guidance: blocker gate 'missing_gl_or_voucher_id' DEMANDS GL account/voucher "
            "columns from shipment data; angles prescribe AR/AP aging and Benford's Law on freight spend.",
            "Natural-language headers ('Shipment Mode', 'Scheduled Delivery Date', 'Line Item Quantity', "
            "'Freight Cost (USD)') are invisible to the router's snake_case keyword map.",
            "usa.gov Socrata source (data.usaid.gov) DNS-unresolvable from this network; used verified GitHub "
            "mirror (byte-identical schema, 10,324 rows).",
        ],
    },
}

datasets = []
for key, r in raw.items():
    g = G[r["dataset_name"]]
    ds = {
        "name": r["dataset_name"],
        "variant": r.get("variant"),
        "source_url": r.get("source_url"),
        "member_file": r.get("member_file"),
        "rows_seen": r["rows_seen"],
        "rows_used": r["rows_used"],
        "findings_rows_used": r.get("findings_rows_used"),
        "expected_industry": g["expected_industry"],
        "routed_industry": r["routed_industry"],
        "routing_decision_industry": r["routing_decision_industry"],
        "routing_correct": g["routing_correct"],
        "routing_note": g["routing_note"],
        "sub_domain": r["sub_domain"],
        "confidence": r["confidence"],
        "expected_behaviors": g["expected_behaviors"],
        "behaviors_caught": g["caught"],
        "behaviors_missed": g["missed"],
        "seconds": r["seconds"],
        "gate_failures": [
            {"gate_id": gf["gate_id"], "severity": gf["severity"], "details": gf["details"]}
            for gf in r["gate_failures"]
        ],
        "finding_ids": [f["finding_id"] for f in r["findings"]],
        "matched_signals": r["introspection"]["matched_signals"],
        "secondary_industries": r["introspection"]["secondary_industries"],
        "analysis_angles": r["introspection"]["analysis_angles"],
        "ground_truth": r.get("ground_truth"),
        "notable_findings": g["notable"],
    }
    datasets.append(ds)

n = len(datasets)
routing_acc = sum(1 for d in datasets if d["routing_correct"]) / n
n_exp = sum(len(d["expected_behaviors"]) for d in datasets)
n_caught = sum(len(d["behaviors_caught"]) for d in datasets)
doc = {
    "domain": "supply_chain",
    "agent": "real-supply-chain-agent",
    "datasets": datasets,
    "summary": {
        "routing_accuracy": round(routing_acc, 4),
        "behavior_recall": round(n_caught / n_exp, 4),
        "expected_behavior_count": n_exp,
        "behaviors_caught_count": n_caught,
        "avg_seconds": round(sum(d["seconds"] for d in datasets) / n, 3),
        "total_rows_seen": sum(d["rows_seen"] for d in datasets),
        "surprises": [
            "Raw unnamed C-MAPSS (col_1..col_26) routed to supply_chain ONLY because 'cmapss' is a dataset-name "
            "hint worth 0.34 affinity; zero structural/keyword signals. Same file under a neutral name would "
            "route GENERAL. Sub-domain fell back to inventory_optimization (all-zero default) and the directive "
            "fabricated that col_1..col_3 'match' (sku_id|warehouse_id|on_hand_inventory|lead_time).",
            "Canonical snake_case names flip C-MAPSS from 0.34/confused to 1.00/correct-sub-domain with "
            "GroupKFold + RUL-cap-125 findings carrying real numbers (3659 cycles uncapped, max 287) — the "
            "harness is excellent inside its canonical dialect and largely blind outside it.",
            "Router supply_chain vocabulary contains no bare tokens (shipment, freight, delivery_date, vendor, "
            "supply_chain, logistics) — so USAID SCMS shipment history routes to ACCOUNTING via 'vendor' x3 "
            "(0.60 vs SC 0.38) and receives hostile guidance (blocker gate demanding GL voucher ids, Benford "
            "and AR/AP-aging angles on freight spend).",
            "Naming the dataset 'dataco_smart_supply_chain' produces ZERO router supply_chain signals; DataCo "
            "lands ecommerce 1.00 and its flagship OTIF storyline (56.6% late-delivery-risk, real 3.49d vs "
            "scheduled 2.89d, 18.65% loss orders) is never analyzed by any angle or finding.",
            "The only late-delivery catch across all non-C-MAPSS datasets came from an Olist-SPECIFIC "
            "ecommerce finding (ECM-FIND-03, 7.73% late) — hardcoded dataset knowledge, not general capability.",
            "Real-data hygiene invisible to the harness: cp1252 mojibake in DataCo (786/2000 rows carry U+FFFD), "
            "UTF-8 BOM in SCMS header, 4126 mixed-type strings in SCMS 'Freight Cost (USD)'.",
        ],
        "verdict": (
            "PASS with caveat inside canonical dialect, FAIL on wild-caught supply-chain data. 4/5 routing "
            "decisions defensible, but behavior recall is 13/25 (52%): the harness nails a canonically-named "
            "C-MAPSS (5/5) and Olist-specific e-commerce logistics (ECM-FIND-03), yet misses run-to-failure "
            "grouping on unnamed telemetry, all OTIF angles on DataCo, and everything on SCMS (misrouted to "
            "accounting). Root cause is vocabulary: token-exact snake_case matching in both router and "
            "findings; natural-language headers ('Days for shipping (real)', 'Shipment Mode') score nothing, "
            "and dataset-name hints ('cmapss') do the routing instead of data structure."
        ),
    },
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2, ensure_ascii=False, default=str)
print("wrote", OUT)
print("routing_accuracy:", doc["summary"]["routing_accuracy"])
print("behavior_recall:", doc["summary"]["behavior_recall"], f"({n_caught}/{n_exp})")
print("avg_seconds:", doc["summary"]["avg_seconds"])
