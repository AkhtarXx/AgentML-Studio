"""Ground-truth quirk statistics for the REAL ecommerce datasets.

Stdlib-only (no pandas). Run from repo root:
    python benchmark/real_data/ecommerce/ground_truth_stats.py
Writes ground_truth_stats.json next to this script.

Round-5 note: the superstore block previously read `superstore.csv` — a leftover
local copy of the REJECTED leonism mirror (10,800 rows incl. 806 junk lines), so
its stats did not match the committed canonical mirror. It now reads
`sample_superstore.csv` (the clean 9,994-row 2014-2017 mirror used for
measurement) and parses the mirror's mixed date separators (M/D/YYYY and
MM-DD-YYYY) explicitly instead of comparing date strings lexicographically.
"""
from __future__ import annotations

import csv
import json
import os
from collections import Counter
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))

_DATE_FORMATS = ("%m/%d/%Y", "%m-%d-%Y")


def rows_of(path: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        return list(csv.DictReader(f))


def num(tok: str | None):
    if tok is None:
        return None
    tok = tok.strip()
    if not tok:
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def sv(tok: str | None) -> str:
    """None-safe string value."""
    return (tok or "").strip()


def parse_mixed_us_date(tok: str | None):
    """Parse the Superstore mirror's mixed M/D/YYYY and MM-DD-YYYY separators."""
    s = sv(tok)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def main() -> None:
    out: dict[str, dict] = {}

    # ---- Superstore (canonical 9,994-row 2014-2017 mirror) ----
    ss = rows_of(os.path.join(HERE, "sample_superstore.csv"))
    order_ids = Counter(r["Order ID"] for r in ss)
    profits = [num(r["Profit"]) for r in ss]
    sales = [num(r["Sales"]) for r in ss]
    quants = [num(r["Quantity"]) for r in ss]
    ragged = sum(1 for r in ss if any(v is None for v in r.values()))
    parsed_dates = [parse_mixed_us_date(r["Order Date"]) for r in ss]
    ship_before = sum(
        1
        for r in ss
        if (d_order := parse_mixed_us_date(r["Order Date"])) is not None
        and (d_ship := parse_mixed_us_date(r["Ship Date"])) is not None
        and d_ship < d_order
    )
    date_fmt_counts = Counter(
        "M/D/YYYY" if "/" in sv(r["Order Date"]) else "MM-DD-YYYY" for r in ss
    )
    out["superstore"] = {
        "rows": len(ss),
        "ragged_rows_missing_fields": ragged,
        "unique_order_ids": len(order_ids),
        "orders_with_multiple_lines": sum(1 for c in order_ids.values() if c > 1),
        "max_lines_per_order": max(order_ids.values()),
        "duplicate_order_id_rows": len(ss) - len(order_ids),
        "negative_profit_rows": sum(1 for p in profits if p is not None and p < 0),
        "negative_sales_rows": sum(1 for s in sales if s is not None and s < 0),
        "negative_quantity_rows": sum(1 for q in quants if q is not None and q < 0),
        "zero_quantity_rows": sum(1 for q in quants if q == 0),
        "ship_date_before_order_date": ship_before,
        "order_date_format_counts": dict(date_fmt_counts),
        "discount_min_max": [
            min(d for d in (num(r["Discount"]) for r in ss) if d is not None),
            max(d for d in (num(r["Discount"]) for r in ss) if d is not None),
        ],
        "profit_min": min(p for p in profits if p is not None),
        "date_range": [
            min(d for d in parsed_dates if d is not None).isoformat(),
            max(d for d in parsed_dates if d is not None).isoformat(),
        ],
    }

    # ---- Telco churn ----
    tc = rows_of(os.path.join(HERE, "telco_customer_churn.csv"))
    blank_total = sum(1 for r in tc if not sv(r["TotalCharges"]))
    churn = Counter(r["Churn"] for r in tc)
    tc_bad_total = [r["customerID"] for r in tc if num(r["TotalCharges"]) is None]
    out["telco_churn"] = {
        "rows": len(tc),
        "blank_total_charges": blank_total,
        "total_charges_unparseable": len(tc_bad_total),
        "churn_counts": dict(churn),
        "churn_rate": round(churn.get("Yes", 0) / len(tc), 4),
        "missing_values_per_col": {
            c: sum(1 for r in tc if not (r[c] or "").strip()) for c in tc[0].keys()
        },
        "tenure_zero_rows": sum(1 for r in tc if num(r["tenure"]) == 0),
        "monthly_charges_min": min(num(r["MonthlyCharges"]) for r in tc),
        "monthly_charges_max": max(num(r["MonthlyCharges"]) for r in tc),
    }

    # ---- Olist orders ----
    ol = rows_of(os.path.join(HERE, "olist_orders_dataset.csv"))
    status = Counter(r["order_status"] for r in ol)
    missing_deliv = sum(1 for r in ol if not sv(r["order_delivered_customer_date"]))
    missing_deliv_by_status: Counter = Counter()
    for r in ol:
        if not sv(r["order_delivered_customer_date"]):
            missing_deliv_by_status[r["order_status"]] += 1
    out["olist_orders"] = {
        "rows": len(ol),
        "unique_order_ids": len(set(r["order_id"] for r in ol)),
        "status_counts": dict(status),
        "canceled": status.get("canceled", 0),
        "unavailable": status.get("unavailable", 0),
        "missing_delivered_customer_date": missing_deliv,
        "missing_delivered_by_status": dict(missing_deliv_by_status),
        "missing_approved_at": sum(1 for r in ol if not sv(r["order_approved_at"])),
        "missing_estimated_delivery": sum(1 for r in ol if not sv(r["order_estimated_delivery_date"])),
        "date_range": [
            min(sv(r["order_purchase_timestamp"]) for r in ol),
            max(sv(r["order_purchase_timestamp"]) for r in ol),
        ],
    }

    # ---- Online Retail ----
    orr = rows_of(os.path.join(HERE, "online_retail.csv"))
    neg_qty = sum(1 for r in orr if num(r["Quantity"]) is not None and num(r["Quantity"]) < 0)
    c_invoice = sum(1 for r in orr if r["InvoiceNo"].strip().upper().startswith("C"))
    zero_price = sum(1 for r in orr if num(r["UnitPrice"]) == 0)
    neg_price = sum(1 for r in orr if num(r["UnitPrice"]) is not None and num(r["UnitPrice"]) < 0)
    miss_cust = sum(1 for r in orr if not (r["CustomerID"] or "").strip())
    miss_desc = sum(1 for r in orr if not (r["Description"] or "").strip())
    dupes = Counter(tuple(r.values()) for r in orr)
    exact_dupes = sum(c for c in dupes.values() if c > 1)
    out["online_retail"] = {
        "rows": len(orr),
        "unique_invoices": len(set(r["InvoiceNo"] for r in orr)),
        "negative_quantity_rows": neg_qty,
        "cancellations_invoice_c": c_invoice,
        "zero_unit_price_rows": zero_price,
        "negative_unit_price_rows": neg_price,
        "missing_customer_id": miss_cust,
        "missing_customer_id_pct": round(miss_cust / len(orr), 4),
        "missing_description": miss_desc,
        "exact_duplicate_rows_total": exact_dupes,
        "countries": len(set(r["Country"] for r in orr)),
        "date_range": [min(r["InvoiceDate"] for r in orr), max(r["InvoiceDate"] for r in orr)],
    }

    path = os.path.join(HERE, "ground_truth_stats.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
