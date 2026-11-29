"""First-10k ground-truth duplicate counts (apples-to-apples with the harness's
10k-sample cluster counts) + first-10k Benford MADs."""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "accounting_validation.json"))

with open(OUT, encoding="utf-8") as f:
    d = json.load(f)

for r in d["datasets"]:
    gt = r["ground_truth"]
    print(
        r["name"],
        "| dup first10k:", gt["duplicates_first10k"]["duplicate_group_count"],
        "groups /", gt["duplicates_first10k"]["rows_in_duplicate_groups"], "rows",
        "| benford first10k MAD:", gt["benford_first10k"].get("first_digit_mad"),
        "| used-rows dup:", gt["duplicates_used_rows"]["duplicate_group_count"],
    )
