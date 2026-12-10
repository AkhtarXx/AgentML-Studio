"""Replay NYC Taxi Fare with a bounded training sample from the complete source."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.kaggle.mle_grading import PIN, grade
from studio.geo_features import paired_location_frame
from studio.geospatial_regression import compare_location_regressors
from studio.tabular_sampling import sample_csv


TASK = "new-york-city-taxi-fare-prediction"
TRAIN_ROWS = 55_413_942
TARGET = "fare_amount"
COORDINATES = ("pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude")
INPUTS = (*COORDINATES, "pickup_datetime", "passenger_count")
DTYPES = dict.fromkeys((*COORDINATES, "passenger_count", TARGET), "float32")
DTYPES["pickup_datetime"] = "string"


def fields(frame):
    date = pd.to_datetime(frame.pickup_datetime, format="mixed", utc=True, errors="coerce")
    local = date.dt.tz_convert("America/New_York")
    features, baseline = paired_location_frame(frame.loc[:, list(COORDINATES)], local, zero_is_missing=True)
    features.insert(len(baseline), "passengers", frame.passenger_count.astype("float32"))
    return features, [*baseline, "passengers"]


def replay(checkout, data, output, sample_size, rounds, threads):
    from sklearn.model_selection import train_test_split

    start = time.monotonic()
    leaderboard = Path("mlebench") / "competitions" / TASK / "leaderboard.csv"
    pointer = subprocess.check_output(["git", "show", f"{PIN}:{leaderboard.as_posix()}"],
                                      cwd=checkout, text=True)
    expected_hash = next(line.removeprefix("oid sha256:") for line in pointer.splitlines()
                         if line.startswith("oid sha256:"))
    with (checkout / leaderboard).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise ValueError("Fetch the pinned leaderboard before grading")
    leaderboard_top = float(pd.read_csv(checkout / leaderboard, usecols=["score"]).score.min())
    public = data / TASK / "prepared" / "public"
    fit_records = sample_csv(public / "labels.csv", rows=TRAIN_ROWS, sample_size=sample_size,
                             usecols=[*INPUTS, TARGET], dtype=DTYPES)
    read_seconds = time.monotonic() - start
    print(f"Scanned {TRAIN_ROWS:,} rows and retained {len(fit_records):,}", file=sys.stderr, flush=True)
    test = pd.read_csv(public / "test.csv", dtype={**DTYPES, "key": str})
    sample = pd.read_csv(public / "sample_submission.csv", dtype={"key": str})
    if len(test) != 9914 or not test.key.equals(sample.key) or not test.key.is_unique or test.key.isna().any():
        raise ValueError("Prediction keys must match the 9,914 published sample keys in order")
    x, raw = fields(fit_records)
    prediction, _ = fields(test)
    target = fit_records.pop(TARGET).to_numpy(copy=True)
    del fit_records
    usable = np.isfinite(target) & (target > 0) & (target <= 500)
    fit, valid = train_test_split(np.flatnonzero(np.isfinite(target)), test_size=.04, random_state=42)
    fit = fit[usable[fit]]
    estimates, comparison = compare_location_regressors(x, target, prediction, raw, fit, valid,
                                                        np.flatnonzero(usable), rounds=rounds, threads=threads)
    print(comparison, file=sys.stderr, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    sample.assign(fare_amount=estimates).to_csv(submission, index=False)
    official = grade(checkout, data, submission, TASK)
    with submission.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "competition": TASK, "mle_bench_commit": PIN, "training_rows_scanned": TRAIN_ROWS,
        "source_feature_values": (TRAIN_ROWS + len(test)) * len(INPUTS), "rows_sampled": len(x),
        "rows_eligible_for_refit": int(usable.sum()), "holdout_rows": len(test), "validation_rows": len(valid),
        **comparison,
        "submission_sha256": fingerprint, "official_grade": official,
        "leaderboard_top_reference": leaderboard_top,
        "csv_scan_seconds": read_seconds, "elapsed_seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "data", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--sample-size", type=int, default=1_500_000)
    parser.add_argument("--rounds", type=int, default=450)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    report = replay(args.checkout, args.data, args.output, args.sample_size, args.rounds, args.threads)
    if sys.platform == "linux":
        import resource

        report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(report, indent=2, allow_nan=False))
