"""Run two small, offline roadmap checks on cached UCI datasets."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import platform
import tempfile
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

from libs.harness_core.training_split import build_split_manifest
from studio.missingness import evaluate_imputation
from studio.trainer import TrainingConfig, train_baseline, verify_training_run


def check_bank(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        start = datetime(2000, 1, 1)
        stride = 27
        rows = [{**row, "source_order_time": (start + timedelta(seconds=index)).isoformat()}
                for index, row in enumerate(reader) if index % stride == 0]
    manifest = build_split_manifest("bank_marketing", 1, rows, target="y", time_column="source_order_time")
    config = TrainingConfig(task="classification", features=["euribor3m", "emp.var.rate", "cons.conf.idx"],
                            budget_seconds=20)
    result = train_baseline(rows, manifest, config)
    verify_training_run(rows, manifest, result)
    return {"source": "https://archive.ics.uci.edu/dataset/222/bank+marketing",
            "member": "bank-additional-full.csv", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "sample_stride": stride, "time_basis": "ordered source row position encoded as synthetic timestamps",
            "rows": len(rows), "test_count": result["test"]["support"],
            "manifest_hash": manifest.manifest_hash, "selected": result["selected"],
            "numpy": result["numpy"], "features": config.features, "scores": result["test"]["scores"]}


def check_beijing(path, include_forecast=False):
    with zipfile.ZipFile(path) as zipped:
        member = next(name for name in zipped.namelist() if name.lower().endswith(".csv"))
        with io.TextIOWrapper(zipped.open(member), encoding="utf-8") as handle:
            rows = list(itertools.islice(csv.DictReader(handle), 1200))
    for row in rows:
        row["observed_time"] = datetime(*(int(row[key]) for key in ("year", "month", "day", "hour"))).isoformat()
    manifest = build_split_manifest("beijing_pm25", 1, rows, target="TEMP", time_column="observed_time")
    report = evaluate_imputation(
        [rows[index] for index in manifest.train_indices], [rows[index] for index in manifest.test_indices],
        column="pm2.5", numeric=True, strategy="gap", time_column="observed_time", sentinels=("NA",), fraction=.1,
    )
    summary = {"source": "https://doi.org/10.24432/C5JS49", "member": member,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows": len(rows), "test_count": len(manifest.test_indices), "manifest_hash": manifest.manifest_hash,
            "mask_seed": report["seed"], "mask_strategy": report["strategy"], "masked_cells": len(report["masked_indices"]),
            "measurement": "pm2.5", "mae_unit": "micrograms per cubic meter", "scores": report["methods"]}
    if include_forecast:
        from studio.datalake import DataLake
        from studio.forecast import ForecastPlan, benchmark_forecast, verify_forecast

        with tempfile.TemporaryDirectory(prefix="agentml-forecast-") as temporary:
            lake = DataLake(temporary)
            lake.register_rows("beijing", [{"time": row["observed_time"], "pm2.5": row["pm2.5"]} for row in rows])
            plan = ForecastPlan(
                snapshot={"dataset": "beijing", "version": 1}, time_column="time", value_column="pm2.5",
                cadence_seconds=3600, season_steps=24, horizons=6, stride_steps=12,
            )
            result = benchmark_forecast(lake, plan)
            if result["status"] != "scored":
                raise RuntimeError("public-data forecast smoke produced no comparable windows")
            verify_forecast(lake, result)
            summary["rolling_forecast"] = {
                key: result[key] for key in ("plan", "source_hash", "scored_window_count",
                                             "candidate_window_count", "skipped_windows", "metrics")
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True, help="cached UCI bank-additional-full.csv")
    parser.add_argument("--beijing", type=Path, required=True, help="cached UCI Beijing PM2.5 single-site ZIP")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--forecast", action="store_true", help="also run the 24-hour seasonal Beijing baseline")
    args = parser.parse_args()
    result = {"scope": "offline application smoke, no model comparison claim", "python": platform.python_version(),
              "bank_marketing": check_bank(args.bank), "beijing_pm25": check_beijing(args.beijing, args.forecast)}
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
