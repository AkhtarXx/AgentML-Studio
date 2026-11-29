"""Final sanity check of the healthcare_validation.json deliverable."""
import json

d = json.load(open(r"benchmark/real_data/healthcare_validation.json", encoding="utf-8"))
print("domain:", d["domain"], "| agent:", d["agent"], "| datasets:", len(d["datasets"]))
for ds in d["datasets"]:
    print(
        f"- {ds['name']}: routed={ds['routed_industry']} "
        f"caught={len(ds['quirks_caught'])} partial={len(ds['quirks_partial'])} "
        f"missed={len(ds['quirks_missed'])} rows={ds['rows_seen']}/{ds['rows_used']}"
    )
print("summary:", {k: v for k, v in d["summary"].items() if k != "surprises"})
print("surprises:", len(d["summary"]["surprises"]))
