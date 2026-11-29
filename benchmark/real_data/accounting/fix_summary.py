"""Fix the summary block of accounting_validation.json (accuracy computation bug:
route_decisions captured record dicts instead of correctness bools) and add a
per-variant routing breakdown. MEASUREMENT ONLY — data already measured."""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "accounting_validation.json"))

with open(OUT, encoding="utf-8") as f:
    doc = json.load(f)

results = doc["datasets"]
route = [(vn, ok) for r in results for vn, ok in r["routing_correct"].items()]
n_correct = sum(1 for _, ok in route if ok)
raw_ok = sum(1 for r in results if r["routing_correct"].get("raw"))
n_exp = sum(len(r["expected_behaviors"]) for r in results)
n_caught = sum(len(r["behaviors_caught"]) for r in results)
secs = [s for r in results for s in (r["seconds"]["raw"], r["seconds"]["headerless_auto"],
        r["seconds"]["headerless_named"]) if s is not None]
n_runs = sum(len(r["variants"]) for r in results)
n_skipped = sum(len(r.get("harness_runs_skipped", [])) for r in results)

s = doc["summary"]
s["routing_accuracy_all_variants"] = round(n_correct / len(route), 4)
s["routing_accuracy_raw"] = round(raw_ok / len(results), 4)
s["routing_breakdown"] = {
    vn: {
        "correct": sum(1 for r in results if r["routing_correct"].get(vn)),
        "general": sum(1 for r in results if r["routed_industry"].get(vn) == "general"),
        "skipped_or_none": sum(1 for r in results if r["routed_industry"].get(vn) is None),
        "total": len(results),
    }
    for vn in ("raw", "headerless_auto", "headerless_named")
}
s["routing_note"] = (
    "raw: 4/4 accounting (Chicago via measured crash-site evidence inside the accounting "
    "harness). headerless_auto: 0/4 — every register collapses to general when column names "
    "are stripped (router affinity is name-token driven). headerless_named: 3/4 accounting; "
    "Chicago skipped as predicted-fatal (voucher-gap OOM), counted as not-correct."
)
s["behavior_recall_raw"] = round(n_caught / n_exp, 4)
s["behaviors_caught_total"] = n_caught
s["behaviors_expected_total"] = n_exp
s["harness_variant_runs"] = n_runs
s["harness_runs_skipped_fatal"] = n_skipped
s["harness_runs_executed"] = n_runs - n_skipped
s["avg_seconds_per_harness_run"] = round(sum(secs) / len(secs), 3)
s["total_seconds_harness"] = round(sum(secs), 3)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2, ensure_ascii=False, default=str)
print("routing_accuracy_all_variants:", s["routing_accuracy_all_variants"])
print("routing_breakdown:", json.dumps(s["routing_breakdown"]))
print("behavior_recall_raw:", s["behavior_recall_raw"])
print("avg_seconds:", s["avg_seconds_per_harness_run"], "over", len(secs), "executed runs")
