"""Show the truncated Benford metric_value snippets (trigger details)."""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "accounting_validation.json"))

with open(OUT, encoding="utf-8") as f:
    d = json.load(f)

for r in d["datasets"]:
    for vn in ("raw", "headerless_named"):
        v = r["variants"][vn]
        for fnd in v["findings"]:
            if fnd["finding_id"] == "acct_finding_benford_and_thresholds":
                print(r["name"], vn, "->", fnd["value"])
                break
