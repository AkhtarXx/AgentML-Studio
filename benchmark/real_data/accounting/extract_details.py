"""Extract per-dataset harness-reported numbers vs ground truth for the report."""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "accounting_validation.json"))

with open(OUT, encoding="utf-8") as f:
    d = json.load(f)

for r in d["datasets"]:
    print("=" * 20, r["name"])
    gt = r["ground_truth"]
    tri = gt.get("duplicates_invoice_triple_used_rows") or {}
    print(
        " GT: dup groups", gt["duplicates_used_rows"]["duplicate_group_count"],
        "| dup rows", gt["duplicates_used_rows"]["rows_in_duplicate_groups"],
        "| share%", gt["duplicates_used_rows"]["duplicate_row_share_pct"],
        "| benford n", gt["benford_used_rows"].get("n"),
        "MAD", gt["benford_used_rows"].get("first_digit_mad"),
        "chi2crit", gt["benford_used_rows"].get("chi_square_exceeds_p05_crit"),
        "| vendors", gt["vendor_cardinality"],
        "| depts", gt["department_cardinality"],
        "| triple dups", tri.get("duplicate_triple_group_count"),
    )
    for vn in ("raw", "headerless_auto", "headerless_named"):
        v = r["variants"][vn]
        fnd = {f["finding_id"]: f for f in v["findings"]}
        ben = fnd.get("acct_finding_benford_and_thresholds")
        dup = fnd.get("acct_finding_duplicate_invoices_and_reversals")
        gen = fnd.get("gen_finding_numeric_summary")
        m = re.search(r"'sample_size': (\d+)", ben["value"]) if ben else None
        c = re.search(r"'duplicate_cluster_count': (\d+)", dup["value"]) if dup else None
        ben_s = (ben["severity"], int(m.group(1))) if m else (ben["severity"] if ben else None)
        dup_s = (dup["severity"], int(c.group(1))) if c else (dup["severity"] if dup else None)
        gates = [g["gate_id"] for g in v["gate_failures"]]
        print(
            " ", vn, "| routed", v["routed_industry"], "| gates_failed", gates,
            "| benford", ben_s, "| dup", dup_s, "| gen_sum", gen["metric"] if gen else None,
        )
