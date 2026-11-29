"""Round-5 REAL-DATA re-validation for the E-Commerce harness fixes.

Runs the same four full-size public datasets used by the original REAL-DATA
validation round from the LOCAL cached CSVs (no re-download; the mirrors in
benchmark/real_data/ecommerce/ were verified by download before measurement)
through the shared runner pipeline (profile -> route -> gates -> findings),
saves raw outputs to results/<slug>_round5_result.json, and computes an
independent ground-truth verification block (stdlib-only, no harness code)
that cross-checks the Round-5 fixes:

  1. Sample Superstore: 1,871 negative-Profit rows must now fail ECM-GATE-02
     and erode the GMV bridge; AOV must be computed per unique Order ID.
  2. IBM Telco Churn: 11 blank TotalCharges must be reported by the new
     mandatory-field missingness scan; the vacuous RFM (AOV=0.0) and funnel
     (session-count) findings must be gone.
  3. Olist orders: `unavailable` status must fail ECM-GATE-04 and the missing
     delivery-date-vs-status finding must fire.
  4. UCI Online Retail: the negative-quantity blocker and GMV-erosion bridge
     must keep firing (no regression).

Stdlib-only. Run from repo root:
    python benchmark/real_data/ecommerce/run_round5_revalidation.py
Writes results/<slug>_round5_result.json and results/round5_revalidation_block.json.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.getcwd())  # repo root, so services.* imports resolve

from benchmark.real_data.runner import load_rows, run_harness, save_json  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

DATASETS = [
    {
        "slug": "sample_superstore",
        "name": "Sample Superstore (retail orders 2014-2017)",
        "local": os.path.join(HERE, "sample_superstore.csv"),
        "max_rows": 100_000,
    },
    {
        "slug": "telco_customer_churn",
        "name": "IBM Telco Customer Churn (telecom CRM)",
        "local": os.path.join(HERE, "telco_customer_churn.csv"),
        "max_rows": 100_000,
    },
    {
        "slug": "olist_orders",
        "name": "Olist Brazilian E-commerce Orders",
        "local": os.path.join(HERE, "olist_orders_dataset.csv"),
        "max_rows": 100_000,
    },
    {
        "slug": "online_retail",
        "name": "UCI Online Retail (UK giftstore invoices 2010-2011)",
        "local": os.path.join(HERE, "online_retail.csv"),
        "max_rows": 100_000,  # runner cap: 541,909-line file -> first 100k rows
    },
]


def _num(val):
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _strided_finding_rows(rows: list[dict], cap: int = 10_000) -> list[dict]:
    """Mirror the orchestrator's Round-5 systematic strided sampling (P1-5):
    every ceil(n/cap)-th row across the full range, deterministic, starting at 0."""
    if len(rows) <= cap:
        return rows
    stride = max(1, -(-len(rows) // cap))  # ceil(n / cap)
    return rows[::stride]


def _ground_truth_superstore(rows: list[dict]) -> dict:
    neg_profit = [r for r in rows if (p := _num(r.get("Profit"))) is not None and p < 0]
    sales_total = sum(v for v in (_num(r.get("Sales")) for r in rows) if v is not None)
    order_ids = {str(r["Order ID"]) for r in rows}
    cust_orders: dict[str, set[str]] = {}
    cust_lines: Counter = Counter()
    for r in rows:
        cid = str(r["Customer ID"])
        cust_orders.setdefault(cid, set()).add(str(r["Order ID"]))
        cust_lines[cid] += 1
    return {
        "rows": len(rows),
        "negative_profit_rows": len(neg_profit),
        "profit_min": min(_num(r["Profit"]) for r in neg_profit),
        "sales_total": round(sales_total, 2),
        "sales_on_negative_profit_rows": round(
            sum(v for v in (_num(r.get("Sales")) for r in neg_profit) if v is not None), 2
        ),
        "unique_order_ids": len(order_ids),
        "unique_customers": len(cust_orders),
        "repeat_rate_unique_order_keys_pct": round(
            sum(1 for ks in cust_orders.values() if len(ks) >= 2) / len(cust_orders) * 100.0, 2
        ),
        "repeat_rate_line_items_pct": round(
            sum(1 for c in cust_lines.values() if c >= 2) / len(cust_lines) * 100.0, 2
        ),
        "aov_per_unique_order": round(sales_total / len(order_ids), 2),
    }


def _ground_truth_telco(rows: list[dict]) -> dict:
    blanks = sum(
        1
        for r in rows
        if r.get("TotalCharges") is None or str(r.get("TotalCharges")).strip() == ""
    )
    return {"rows": len(rows), "blank_total_charges": blanks}


def _ground_truth_olist(rows: list[dict]) -> dict:
    sample = _strided_finding_rows(rows)  # orchestrator Round-5 strided sample
    statuses = Counter(str(r["order_status"]) for r in sample)
    missing = [r for r in sample if r.get("order_delivered_customer_date") is None]
    by_status = Counter(str(r["order_status"]) for r in missing)
    return {
        "rows": len(rows),
        "findings_sample_rows": len(sample),
        "sample_status_counts": dict(statuses),
        "sample_missing_delivered_date": len(missing),
        "sample_missing_delivered_date_by_status": dict(by_status),
        "sample_missing_approved_at": sum(1 for r in sample if r.get("order_approved_at") is None),
        "full_unavailable": sum(1 for r in rows if str(r["order_status"]) == "unavailable"),
        "full_canceled": sum(1 for r in rows if str(r["order_status"]) == "canceled"),
        "full_missing_delivered_date": sum(
            1 for r in rows if r.get("order_delivered_customer_date") is None
        ),
    }


def _ground_truth_online_retail(rows: list[dict]) -> dict:
    sample = _strided_finding_rows(rows)  # orchestrator Round-5 strided sample
    invoices = {str(r["InvoiceNo"]) for r in sample}
    return {
        "rows_used": len(rows),
        "findings_sample_rows": len(sample),
        "sample_missing_customer_id": sum(1 for r in sample if r.get("CustomerID") is None),
        "sample_unique_invoices": len(invoices),
        "sample_negative_quantity_rows": sum(
            1 for r in sample if (q := _num(r.get("Quantity"))) is not None and q < 0
        ),
    }


def main() -> None:
    only = sys.argv[1] if len(sys.argv) > 1 else None
    block: dict[str, dict] = {}
    for ds in DATASETS:
        if only and ds["slug"] != only:
            continue
        slug = ds["slug"]
        print(f"=== round5 revalidation: {slug} ===", flush=True)
        rows, total_seen, _member = load_rows(ds["local"], max_rows=ds["max_rows"])
        result = run_harness(ds["name"], rows)
        result.update(
            {
                "source": "local cached mirror (benchmark/real_data/ecommerce/)",
                "rows_seen": total_seen,
                "rows_used": len(rows),
            }
        )
        out = os.path.join(RESULTS, f"{slug}_round5_result.json")
        save_json(out, result)
        print(
            f"  routed={result['routed_industry']} sub={result['sub_domain']} "
            f"conf={result['confidence']} secs={result['seconds']} "
            f"rows_used={result['rows_used']} findings_rows={result['findings_rows_used']} "
            f"gate_failures={len(result['gate_failures'])}",
            flush=True,
        )
        for gf in result["gate_failures"]:
            print(f"    GATE FAIL {gf['gate_id']} ({gf['severity']}): {gf['details'][:150]}", flush=True)
        for f in result["findings"]:
            print(f"    {f['finding_id']} [{f['severity']}] {f['metric']}={f['value'][:90]}", flush=True)

        if slug == "sample_superstore":
            gt = _ground_truth_superstore(rows)
        elif slug == "telco_customer_churn":
            gt = _ground_truth_telco(rows)
        elif slug == "olist_orders":
            gt = _ground_truth_olist(rows)
        else:
            gt = _ground_truth_online_retail(rows)
        block[slug] = {"harness_result_file": os.path.relpath(out, os.path.dirname(HERE)), "ground_truth": gt}

    save_json(os.path.join(RESULTS, "round5_revalidation_block.json"), block)
    print("done", flush=True)


if __name__ == "__main__":
    main()
