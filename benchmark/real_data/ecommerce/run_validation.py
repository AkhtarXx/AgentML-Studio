"""REAL-DATA ecommerce validation: run 4 full-size public retail/e-commerce
datasets through the shared runner (download -> load -> full harness pipeline).

Stdlib-only. Run from repo root:
    python benchmark/real_data/ecommerce/run_validation.py

Saves one raw measurement dict per dataset to
benchmark/real_data/ecommerce/results/<slug>_result.json
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.getcwd())  # repo root, so services.* imports resolve

from benchmark.real_data.runner import run_full, save_json  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

DATASETS = [
    {
        "slug": "sample_superstore",
        "name": "Sample Superstore (retail orders 2014-2017)",
        "url": "https://raw.githubusercontent.com/JeremyISL-Hub/Sample_Superstore/main/Sample_%20Superstore.csv",
        "local": os.path.join(HERE, "sample_superstore.csv"),
        "expected_industry": "ecommerce",
        "expected_notes": [
            "classic Tableau Sample Superstore mirror (9,994 line items)",
            "duplicate Order IDs across multi-line orders (4,985 dup lines / 5,009 unique orders)",
            "1,871 line items with negative Profit (returns/losses)",
            "Ship Date vs Order Date fulfillment funnel; mixed date separators (M/D/YYYY and MM-DD-YYYY)",
        ],
    },
    {
        "slug": "telco_customer_churn",
        "name": "IBM Telco Customer Churn (telecom CRM)",
        "url": "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
        "local": os.path.join(HERE, "telco_customer_churn.csv"),
        "expected_industry": "ecommerce",
        "expected_notes": [
            "IBM sample telco churn dataset (7,043 customers)",
            "11 blank TotalCharges strings (zero-tenure new customers)",
            "26.5% churn class imbalance",
            "customerID identifier column; MonthlyCharges/TotalCharges monetary columns",
            "routing is an edge case: telecom CRM churn, no dedicated telecom industry exists",
        ],
    },
    {
        "slug": "olist_orders",
        "name": "Olist Brazilian E-commerce Orders",
        "url": "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_orders_dataset.csv",
        "local": os.path.join(HERE, "olist_orders_dataset.csv"),
        "expected_industry": "ecommerce",
        "expected_notes": [
            "official Olist mirror, full 99,441 orders",
            "order_status contains canceled (625) and unavailable (609)",
            "2,965 orders missing order_delivered_customer_date (2.98% delivery date gap)",
            "order_purchase_timestamp / estimated vs actual delivery funnel",
        ],
    },
    {
        "slug": "online_retail",
        "name": "UCI Online Retail (UK giftstore invoices 2010-2011)",
        "url": "https://raw.githubusercontent.com/Huyen-P/UCI_Online_Retail_Analysis/main/01_online_retail_main.csv",
        "local": os.path.join(HERE, "online_retail.csv"),
        "expected_industry": "ecommerce",
        "expected_notes": [
            "full UCI Online Retail mirror (541,909 invoice lines; runner caps at 100k)",
            "10,624 negative Quantity lines; 9,288 C-prefixed cancellation invoices",
            "135,080 lines missing CustomerID (24.9%); 1,454 missing Description",
            "2,519 zero UnitPrice lines; 10,147 exact duplicate rows",
            "day-first InvoiceDate format (D/M/YYYY H:MM)",
        ],
    },
]


def main() -> None:
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for ds in DATASETS:
        if only and ds["slug"] != only:
            continue
        print(f"=== running {ds['slug']} ===", flush=True)
        result = run_full(
            dataset_name=ds["name"],
            url=ds["url"],
            local_path=ds["local"],
            expected_industry=ds["expected_industry"],
            expected_notes=ds["expected_notes"],
        )
        out = os.path.join(RESULTS, f"{ds['slug']}_result.json")
        save_json(out, result)
        print(
            f"  -> routed={result['routed_industry']} sub={result['sub_domain']} "
            f"conf={result['confidence']} secs={result['seconds']} "
            f"rows_seen={result['rows_seen']} rows_used={result['rows_used']} "
            f"findings={len(result['findings'])} gate_failures={len(result['gate_failures'])}",
            flush=True,
        )
    print("done")


if __name__ == "__main__":
    main()
