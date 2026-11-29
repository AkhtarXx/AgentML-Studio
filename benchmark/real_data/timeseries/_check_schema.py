import json

with open(r"benchmark\real_data\timeseries_validation.json", encoding="utf-8") as f:
    d = json.load(f)
assert d["domain"] == "timeseries" and d["agent"] == "real-timeseries-agent"
req = {"name", "source_url", "rows_seen", "rows_used", "expected_industry", "routed_industry",
       "routing_correct", "expected_behaviors", "behaviors_caught", "behaviors_missed",
       "seconds", "notable_findings"}
tot_e = tot_c = tot_m = 0
for ds in d["datasets"]:
    missing = req - set(ds)
    assert not missing, (ds["name"], missing)
    n_e, n_c, n_m = (len(ds["expected_behaviors"]), len(ds["behaviors_caught"]), len(ds["behaviors_missed"]))
    tot_e += n_e; tot_c += n_c; tot_m += n_m
    print(f"{ds['name']:22s} rows={ds['rows_seen']:>6} routed={ds['routed_industry']:10s} "
          f"correct={ds['routing_correct']} exp={n_e} caught={n_c} missed={n_m} sec={ds['seconds']}")
s = d["summary"]
print("summary keys ok:", all(k in s for k in {"routing_accuracy", "behavior_recall", "avg_seconds", "surprises"}))
print("totals: expected", tot_e, "caught", tot_c, "missed", tot_m,
      "| recall incl. 0.5 partial =", round((tot_c + 0.5) / tot_e, 3))
ra = round(sum(1 for x in d["datasets"] if x["routing_correct"]) / len(d["datasets"]), 2)
print("routing_accuracy matches:", s["routing_accuracy"] == ra, f"({ra})")
print("JSON valid; schema complete.")
