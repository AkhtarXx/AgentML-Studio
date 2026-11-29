"""Diagnostics for the REAL-DATA timeseries validation (read-only).

Answers:
  A) WHY did airline route to general? Dump router scores + signals for all 4.
  B) Counterfactual: what would the TimeSeriesHarness have found on airline
     (TS_FINDING_03 ADF/KPSS regime matrix on n=144)? Also full untruncated
     TS_FINDING_03 metrics for sunspots/aapl/beijing.
  C) Ground truth from the raw files: airline/sunspots monthly grid completeness,
     beijing pm2.5 NA counts (full + first 10k findings window), aapl gap
     decomposition (weekend-structural vs weekday-exchange-holiday).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from datetime import date, datetime, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from benchmark.real_data.runner import load_rows  # noqa: E402
from libs.harness_core.profiler import profile_tabular_data  # noqa: E402
from services.router_service.classifier import DomainRouterClassifier  # noqa: E402
from services.timeseries_harness.harness import TimeSeriesHarness  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FILES = {
    "airline": (os.path.join(DATA, "airline-passengers.csv"), "airline_passengers"),
    "sunspots": (os.path.join(DATA, "monthly-sunspots.csv"), "monthly_sunspots"),
    "beijing": (os.path.join(DATA, "beijing_pm25.zip"), "beijing_pm25"),
    "aapl": (os.path.join(DATA, "appl_1980_2014.csv"), "appl_1980_2014"),
}

out: dict = {}

# ---------------------------------------------------------------- A) routing internals
router = DomainRouterClassifier()
routing = {}
for key, (path, name) in FILES.items():
    rows, total, _ = load_rows(path)
    entry = {}
    for label, ds_name in (("natural", name), ("neutral", "uploaded_dataset")):
        profile = profile_tabular_data(ds_name, rows)
        dec = router.route(profile)
        entry[label] = {
            "primary": str(dec.primary_industry),
            "confidence": round(float(dec.confidence), 4),
            "scores": {k: v for k, v in sorted(dec.scores.items(), key=lambda kv: -kv[1])},
            "signals": dec.matched_signals,
            "is_multi_perspective": dec.is_multi_perspective,
        }
    routing[key] = entry
    print(f"[route] {key}: natural={entry['natural']['primary']} scores={entry['natural']['scores']}", flush=True)
out["routing"] = routing

# ---------------------------------------------------------------- B) counterfactual TS harness
ts = TimeSeriesHarness()
harness_counterfactual = {}
for key, (path, name) in FILES.items():
    rows, total, _ = load_rows(path)
    profile = profile_tabular_data(name, rows)
    sample = rows[:10000]  # mirror the orchestrator's MAX_FINDING_ROWS cap
    findings = ts.compute_real_data_findings(profile, sample)
    f03 = next((f for f in findings if f.finding_id == "TS_FINDING_03_NON_STATIONARITY_AND_AUTOCORRELATION"), None)
    f02 = next((f for f in findings if f.finding_id == "TS_FINDING_02_TEMPORAL_GRID_AND_GAPS"), None)
    f05 = next((f for f in findings if f.finding_id == "TS_FINDING_05_TARGET_GAP_MISSINGNESS"), None)
    harness_counterfactual[key] = {
        "sub_domain_if_ts": ts.detect_sub_domain(profile),
        "affinity_if_ts": round(ts.detect_affinity(profile), 4),
        "ts_finding_03_metric": (f03.metric_value if f03 else None),
        "ts_finding_02_metric": (f02.metric_value if f02 else None),
        "ts_finding_05_metric": (f05.metric_value if f05 else None),
        "all_finding_ids": [f.finding_id for f in findings],
    }
    print(f"[cf] {key}: subdomain={harness_counterfactual[key]['sub_domain_if_ts']} "
          f"affinity={harness_counterfactual[key]['affinity_if_ts']}", flush=True)
    print(f"     F03={json.dumps(harness_counterfactual[key]['ts_finding_03_metric'], default=str)[:400]}", flush=True)
out["harness_counterfactual"] = harness_counterfactual

# ---------------------------------------------------------------- C) ground truth from raw files
gt: dict = {}

# airline: verify contiguous monthly grid 1949-01..1960-12
with open(FILES["airline"][0], encoding="utf-8") as f:
    r = list(csv.DictReader(f))
months = [datetime.strptime(x["Month"], "%Y-%m") for x in r]
gaps_airline = sum(1 for i in range(1, len(months)) if (months[i] - months[i - 1]).days != 28 + 4)  # ~30-31d; use below
gaps_airline = sum(1 for i in range(1, len(months)) if months[i].month != months[i - 1].month % 12 + 1 or months[i].year * 12 + months[i].month != months[i - 1].year * 12 + months[i - 1].month + 1)
gt["airline"] = {"rows": len(r), "first": r[0]["Month"], "last": r[-1]["Month"],
                 "missing_months": gaps_airline, "duplicates": len(r) - len(set(x['Month'] for x in r))}

# sunspots: verify contiguous monthly grid
with open(FILES["sunspots"][0], encoding="utf-8") as f:
    r = list(csv.DictReader(f))
sp_months = [datetime.strptime(x["Month"], "%Y-%m") for x in r]
sp_idx = [d.year * 12 + d.month for d in sp_months]
sp_sorted = sorted(sp_idx)
gt["sunspots"] = {"rows": len(r), "first": r[0]["Month"], "last": r[-1]["Month"],
                  "missing_months": sum(1 for i in range(1, len(sp_sorted)) if sp_sorted[i] != sp_sorted[i - 1] + 1),
                  "duplicates": len(r) - len(set(sp_idx)),
                  "out_of_order_rows": sum(1 for i in range(1, len(sp_idx)) if sp_idx[i] < sp_idx[i - 1]),
                  "min_val": min(float(x["Sunspots"]) for x in r), "max_val": max(float(x["Sunspots"]) for x in r)}

# beijing: NA counts for pm2.5 (full file and first 10k rows window) + hourly grid truth
rows_bj, total_bj, _ = load_rows(FILES["beijing"][0])
na_all = sum(1 for x in rows_bj if x.get("pm2.5") is None)
na_10k = sum(1 for x in rows_bj[:10000] if x.get("pm2.5") is None)
# compose timestamps and verify the hourly grid
ts_keys = set()
for x in rows_bj:
    try:
        ts_keys.add(datetime(int(x["year"]), int(x["month"]), int(x["day"]), int(x["hour"])))
    except Exception:
        pass
t0, t1 = min(ts_keys), max(ts_keys)
expected = int((t1 - t0).total_seconds() // 3600) + 1
gt["beijing"] = {"rows": len(rows_bj), "pm25_na_total": na_all, "pm25_na_ratio_total": round(na_all / len(rows_bj), 4),
                 "pm25_na_first_10k": na_10k, "pm25_na_ratio_first_10k": round(na_10k / min(10000, len(rows_bj)), 4),
                 "hourly_grid_expected_steps": expected, "hourly_grid_distinct_steps": len(ts_keys),
                 "hourly_grid_missing_steps": expected - len(ts_keys), "span": f"{t0} .. {t1}",
                 "columns": list(rows_bj[0].keys())}

# aapl: decompose gaps (weekend-structural vs weekday-holiday) on sorted unique dates
with open(FILES["aapl"][0], encoding="utf-8") as f:
    r = list(csv.DictReader(f))
dates = sorted(set(date.fromisoformat(x["Date"]) for x in r))
all_gaps = 0
weekend_only_gaps = 0
weekday_holiday_gaps = 0
missing_steps_no_exempt = 0
missing_steps_weekend_exempt = 0
for i in range(1, len(dates)):
    d0, d1 = dates[i - 1], dates[i]
    ndays = (d1 - d0).days
    if ndays <= 1:
        continue
    all_gaps += 1
    missing_steps_no_exempt += ndays - 1
    skipped = [d0 + timedelta(days=k) for k in range(1, ndays)]
    if all(d.weekday() >= 5 for d in skipped):
        weekend_only_gaps += 1
        missing_steps_weekend_exempt += ndays - 1
    else:
        weekday_holiday_gaps += 1
        missing_steps_weekend_exempt += ndays - 1
gt["aapl"] = {"rows": len(r), "first": str(dates[0]), "last": str(dates[-1]),
              "distinct_dates": len(dates),
              "gaps_gt_1day_total": all_gaps, "missing_steps_no_exemption": missing_steps_no_exempt,
              "weekend_only_gap_intervals": weekend_only_gaps,
              "weekday_exchange_holiday_gap_intervals": weekday_holiday_gaps,
              "missing_steps_after_weekend_exemption": missing_steps_weekend_exempt,
              "reverse_chronological": r[0]["Date"] > r[-1]["Date"]}
out["ground_truth"] = gt
print(json.dumps(gt, indent=2, default=str), flush=True)

with open(os.path.join(HERE, "diagnostics_raw.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, default=str)
print("saved -> diagnostics_raw.json", flush=True)
