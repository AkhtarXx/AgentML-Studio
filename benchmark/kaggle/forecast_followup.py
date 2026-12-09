"""Replay the forecasting fix on M5 daily and M4 hourly data."""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import pandas as pd

from benchmark.kaggle import m5_replay
from studio.datalake import DataLake
from studio.forecast import ForecastPlan, benchmark_forecast, verify_forecast


def m5_daily(inputs, historical_report):
    saved = json.loads(historical_report.read_text(encoding="utf-8"))
    cases = [case for case in saved["cases"] if case["group"] == "m5_accuracy_historical"]
    if len(cases) != 29 or any(case["test_days"][1] > 1941 for case in cases):
        raise ValueError("Expected the 29 pre-holdout M5 validation windows")
    validation = {
        "seasonal_naive": median(case["loss"] for case in cases),
        "four_week_weekday_mean": median(case["reference_loss"] for case in cases),
    }
    selected = min(validation, key=validation.get)
    results = m5_replay.replay(
        inputs / "m5.zip", inputs / "accuracy-winner.zip", inputs / "official.xlsx",
        inputs / "uncertainty-winner.csv",
    )
    if results["inputs_sha256"]["m5.zip"] != saved["inputs_sha256"]["m5.zip"]:
        raise ValueError("The M5 archive differs from the historical replay")
    return {
        "validation_windows": len(cases), "validation_median_wrmsse": validation,
        "selected": selected, "holdout_days": results["test_days"],
        "holdout_wrmsse": {method: score["overall"] for method, score in results["accuracy_wrmsse"].items()},
        "input_sha256": results["inputs_sha256"]["m5.zip"],
    }


def m4_hourly(inputs):
    train_path, test_path = inputs / "m4-hourly-train.csv", inputs / "m4-hourly-test.csv"
    historical = pd.read_csv(train_path, index_col=0)
    actuals = pd.read_csv(test_path, index_col=0).reindex(historical.index)
    horizon = 48
    train_steps = 240
    if len(historical) != 414 or actuals.shape != (414, horizon) or actuals.isna().any().any():
        raise ValueError("Expected 414 matching M4 series with 48 holdout observations each")
    start = datetime(2020, 1, 1)
    timestamps = [(start + timedelta(hours=i)).isoformat() for i in range(train_steps + horizon)]
    rows = []
    for series in historical.index:
        history = historical.loc[series].dropna().tolist()
        if len(history) < train_steps:
            raise ValueError(f"Short M4 series {series}")
        values = history[-train_steps:] + actuals.loc[series].tolist()
        rows.extend({"step": stamp, "series": series, "value": value} for stamp, value in zip(timestamps, values))

    # The M4 files supply ordered observations. Aligned relative timestamps
    # encode their hourly positions and the common train/test boundary.
    with TemporaryDirectory() as directory:
        lake = DataLake(directory)
        lake.register_rows("m4_hourly", rows)
        plan = ForecastPlan(
            snapshot={"dataset": "m4_hourly", "version": 1},
            time_column="step", entity_column="series", value_column="value",
            cadence_seconds=3600, season_steps=24, horizons=horizon, stride_steps=horizon,
            max_windows=2000, seasonal_mean_cycles=4, selection_cutoff=timestamps[train_steps - 1],
        )
        report = benchmark_forecast(lake, plan)
        verify_forecast(lake, report)
    selection = report["selection"]
    if selection["holdout_windows"] != len(historical) or selection["validation_windows"] != 3 * len(historical):
        raise ValueError("Unexpected M4 validation or holdout coverage")
    return {
        "series": len(historical), "horizon": horizon, "season_steps": plan.season_steps,
        "validation_windows": selection["validation_windows"], "validation_mae": selection["validation_mae"],
        "selected": selection["selected_method"], "holdout_windows": selection["holdout_windows"],
        "holdout_mae": {
            method: mean(row["mae"] for row in metrics)
            for method, metrics in selection["holdout_metrics"].items()
        },
        "inputs_sha256": {path.name: m5_replay.file_digest(path) for path in (train_path, test_path)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_directory", type=Path)
    parser.add_argument("historical_replay", type=Path)
    args = parser.parse_args()
    print(json.dumps({
        "m5_daily": m5_daily(args.data_directory, args.historical_replay),
        "m4_hourly": m4_hourly(args.data_directory),
    }, indent=2, allow_nan=False))
