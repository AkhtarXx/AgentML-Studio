"""REAL-DATA timeseries validation: 4 public full-size time-series datasets.

MEASUREMENT ONLY - imports the shared runner, never mutates harness state.

Run from repo root:
    python -m benchmark.real_data.timeseries.run_timeseries [airline|sunspots|beijing|aapl|all]

Each dataset is run through run_full() twice on identical rows:
  - "natural": dataset_name = the file-derived name a real user would submit
  - "probe":   dataset_name = "uploaded_dataset" (neutral) to measure
               routing name-dependence on the same rows.
Raw machine results are written to results_raw.json next to this script.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from benchmark.real_data.runner import download, load_rows, run_harness, save_json  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

NEUTRAL_NAME = "uploaded_dataset"

DATASETS = [
    {
        "key": "airline",
        "natural_name": "airline_passengers",
        "url": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv",
        "local": os.path.join(DATA_DIR, "airline-passengers.csv"),
    },
    {
        "key": "sunspots",
        "natural_name": "monthly_sunspots",
        "url": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/monthly-sunspots.csv",
        "local": os.path.join(DATA_DIR, "monthly-sunspots.csv"),
    },
    {
        "key": "beijing",
        "natural_name": "beijing_pm25",
        "url": "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip",
        "local": os.path.join(DATA_DIR, "beijing_pm25.zip"),
    },
    {
        "key": "aapl",
        "natural_name": "appl_1980_2014",
        "url": "https://raw.githubusercontent.com/guipsamora/pandas_exercises/master/09_Time_Series/Apple_Stock/appl_1980_2014.csv",
        "local": os.path.join(DATA_DIR, "appl_1980_2014.csv"),
    },
]


def run_one(spec: dict) -> dict:
    download(spec["url"], spec["local"])
    rows, total, member = load_rows(spec["local"])
    print(f"[{spec['key']}] {member}: rows_seen={total} rows_used={len(rows)}", flush=True)
    natural = run_harness(spec["natural_name"], rows)
    natural.update({"variant": "natural_name", "source_url": spec["url"], "member_file": member,
                    "rows_seen": total, "rows_used": len(rows)})
    print(f"[{spec['key']}] natural -> {natural['routed_industry']} conf={natural['confidence']} "
          f"{natural['seconds']}s findings={len(natural['findings'])} gate_fail={natural['gate_failures']}", flush=True)
    probe = run_harness(NEUTRAL_NAME, rows)
    probe.update({"variant": "neutral_name_probe", "source_url": spec["url"], "member_file": member,
                  "rows_seen": total, "rows_used": len(rows)})
    print(f"[{spec['key']}] probe  -> {probe['routed_industry']} conf={probe['confidence']} "
          f"{probe['seconds']}s findings={len(probe['findings'])} gate_fail={probe['gate_failures']}", flush=True)
    return {"spec": {k: spec[k] for k in ("key", "natural_name", "url")},
            "natural": natural, "probe": probe, "sample_first_row": rows[0] if rows else None,
            "sample_last_row": rows[-1] if rows else None}


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    specs = [s for s in DATASETS if which in ("all", s["key"])]
    out_path = os.path.join(HERE, "results_raw.json")
    existing = []
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            try:
                existing = json.load(f)
            except Exception:
                existing = []
    done_keys = {e["spec"]["key"] for e in existing}
    for spec in specs:
        if spec["key"] in done_keys:
            print(f"[{spec['key']}] already measured, skipping (delete results_raw.json to redo)", flush=True)
            continue
        existing.append(run_one(spec))
        save_json(out_path, existing)
    print(f"saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
