"""Evaluate the geographic regression workflow on City of Chicago taxi fares."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from studio.geo_features import paired_location_frame
from studio.geospatial_regression import compare_location_regressors


SOURCE = "https://data.cityofchicago.org/resource/ajtu-isnz.csv"
COORDINATES = [f"{end}_centroid_{axis}" for end in ("pickup", "dropoff") for axis in ("latitude", "longitude")]
START, VALIDATION, HOLDOUT, STOP = "2024-02-01", "2024-02-12", "2024-02-15", "2024-02-22"
EXPORT_LIMIT = 1_000_000
QUERY = {
    "$select": ",".join(["trip_id", "trip_start_timestamp", *COORDINATES, "fare"]),
    "$where": f"trip_start_timestamp >= '{START}T00:00:00' AND trip_start_timestamp < '{STOP}T00:00:00'",
    "$order": "trip_start_timestamp,trip_id",
    "$limit": EXPORT_LIMIT,
}


def replay(path, rounds, threads):
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    start = time.monotonic()
    with path.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    records = pd.read_csv(path, dtype=dict.fromkeys([*COORDINATES, "fare"], "float32"))
    date = pd.to_datetime(records.trip_start_timestamp, format="mixed", errors="coerce")
    if (len(records) >= EXPORT_LIMIT or not records.trip_id.is_unique or records.trip_id.isna().any()
            or not (date.ge(START) & date.lt(STOP)).all()):
        raise ValueError("Expected unique Chicago trips within the complete requested export window")
    features, baseline = paired_location_frame(records[COORDINATES], date)
    target = records.fare.to_numpy()
    finite = np.isfinite(target)
    fit_allowed = finite & (target > 0) & (target <= 500)
    fit = np.flatnonzero(fit_allowed & date.lt(VALIDATION))
    valid = np.flatnonzero(finite & date.ge(VALIDATION) & date.lt(HOLDOUT))
    refit = np.flatnonzero(fit_allowed & date.lt(HOLDOUT))
    test = np.flatnonzero(finite & date.ge(HOLDOUT))
    if min(len(fit), len(valid), len(test)) < 100:
        raise ValueError("The three time windows must each contain at least 100 usable Chicago trips")
    predictions, comparison = compare_location_regressors(
        features, target, features.iloc[test], baseline, fit, valid, refit, rounds=rounds, threads=threads,
    )
    heldout_fares = target[test]
    fare_range = fit_allowed[test]
    has_distance = features.great_circle_km.iloc[test].notna().to_numpy()
    groups = {"within_fit_fare_range": fare_range, "outside_fit_fare_range": ~fare_range,
              "with_both_locations": has_distance, "missing_location": ~has_distance}
    slices = {
        name: {"rows": int(mask.sum()), "rmse": float(root_mean_squared_error(heldout_fares[mask], predictions[mask]))}
        for name, mask in groups.items() if mask.any()
    }
    return {
        "dataset": "City of Chicago Taxi Trips (2024–)", "source": SOURCE, "query": QUERY,
        "input_sha256": fingerprint, "source_rows": len(records), "first_date": START,
        "validation_start": VALIDATION, "holdout_start": HOLDOUT, "exclusive_end": STOP,
        "fit_rows": len(fit), "validation_rows": len(valid), "refit_rows": len(refit), "holdout_rows": len(test),
        "holdout_rmse": float(root_mean_squared_error(heldout_fares, predictions)),
        "holdout_mae": float(mean_absolute_error(heldout_fares, predictions)),
        "holdout_mean_baseline_rmse": float(root_mean_squared_error(
            heldout_fares, np.full(len(test), np.mean(target[refit], dtype=np.float64)),
        )),
        "holdout_slices": slices, **comparison,
        "elapsed_seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--rounds", type=int, default=450)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        from shutil import copyfileobj
        from urllib.parse import urlencode
        from urllib.request import urlopen

        with urlopen(f"{SOURCE}?{urlencode(QUERY)}", timeout=120) as response, args.csv.open("xb") as file:
            try:
                copyfileobj(response, file, length=1024 * 1024)
            except BaseException:
                file.close()
                args.csv.unlink()
                raise
    print(json.dumps(replay(args.csv, args.rounds, args.threads), indent=2, allow_nan=False))
