"""Forecast next-hour PM2.5 on the UCI Beijing station records."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd

from studio.sequence_features import causal_history


SOURCE = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
SIGNALS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
VALIDATION = "2016-01-01"
HOLDOUT = "2016-07-01"


def read_stations(path):
    with ZipFile(path) as outer:
        embedded = next((name for name in outer.namelist() if name.lower().endswith(".zip")), None)
        with (ZipFile(BytesIO(outer.read(embedded))) if embedded else nullcontext(outer)) as archive:
            names = sorted(name for name in archive.namelist()
                           if PurePosixPath(name).name.startswith("PRSA_Data_") and name.endswith(".csv"))
            if len(names) != 12:
                raise ValueError("Expected the twelve published station CSV files")
            stations = []
            for name in names:
                with archive.open(name) as stream:
                    frame = pd.read_csv(stream, usecols=["station", "year", "month", "day", "hour", *SIGNALS])
                if frame.station.nunique() != 1:
                    raise ValueError("Each published file must represent one station")
                stations.append(frame)
    data = pd.concat(stations, ignore_index=True)
    date = pd.to_datetime(data[["year", "month", "day", "hour"]])
    data = data.assign(date=date).sort_values(["station", "date"], ignore_index=True)
    if data.duplicated(["station", "date"]).any():
        raise ValueError("A station contains more than one observation in an hour")
    return data


def replay(path, rounds, threads):
    import lightgbm as lgb
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    data = read_stations(path)
    timestamp = data.date
    starts = (data.station.ne(data.station.shift()) | timestamp.diff().ne(pd.Timedelta(hours=1))).to_numpy()
    clock = (timestamp - timestamp.min()).dt.total_seconds().to_numpy() / 3600
    target_date = timestamp + pd.Timedelta(hours=1)
    target = data["PM2.5"].shift(-1).to_numpy(copy=True)
    target[np.r_[starts[1:], True]] = np.nan
    observed = np.isfinite(target)
    fit = (target_date.lt(VALIDATION) & observed).to_numpy()
    valid = (target_date.ge(VALIDATION) & target_date.lt(HOLDOUT) & observed).to_numpy()
    test = (target_date.ge(HOLDOUT) & observed).to_numpy()

    # LightGBM uses alphanumeric feature names for interoperable saved metadata.
    raw = data[[*SIGNALS, "hour", "month"]].astype("float32").rename(columns={"PM2.5": "PM25"})
    raw["weekday"] = timestamp.dt.dayofweek.astype("float32")
    raw["station"] = data.station.astype("category")
    extra = {}
    for column in ("PM25", "PM10", "TEMP", "WSPM"):
        derived = causal_history(clock, raw[column], starts, lags=(1, 3, 6, 24))
        extra.update({f"{column}_{name}": values for name, values in derived.items()
                      if name.startswith(("lag_", "change_"))})
    with_history = pd.concat([raw, pd.DataFrame(extra, index=raw.index)], axis=1)
    candidates = {"snapshot": raw, "causal_history": with_history}
    most_recent = raw.PM25.groupby(starts.cumsum()).ffill()

    def persistence(training):
        return most_recent.fillna(float(np.median(target[training]))).to_numpy()

    def model(iterations):
        return lgb.LGBMRegressor(objective="regression_l1", n_estimators=iterations, learning_rate=.07,
                                 num_leaves=47, min_child_samples=60, n_jobs=threads, random_state=42,
                                 deterministic=True, force_col_wise=True, verbosity=-1)

    scores = {"persistence": float(mean_absolute_error(target[valid], persistence(fit)[valid]))}
    iterations = {}
    for name, matrix in candidates.items():
        fitted = model(rounds).fit(matrix.loc[fit], target[fit], eval_set=[(matrix.loc[valid], target[valid])],
                                   callbacks=[lgb.early_stopping(20, first_metric_only=True, verbose=False)])
        prediction = np.maximum(fitted.predict(matrix.loc[valid]), 0)
        scores[name] = float(mean_absolute_error(target[valid], prediction))
        iterations[name] = int(fitted.best_iteration_)
    selected = min(scores, key=scores.get)
    refit = fit | valid
    persistence_test = persistence(refit)[test]
    if selected == "persistence":
        estimates = persistence_test
    else:
        matrix = candidates[selected]
        final = model(iterations[selected]).fit(matrix.loc[refit], target[refit])
        estimates = np.maximum(final.predict(matrix.loc[test]), 0)
    with path.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "dataset": "Beijing Multi-Site Air-Quality Data", "source": SOURCE, "archive_sha256": fingerprint,
        "input_rows": len(data), "stations": data.station.nunique(), "horizon_hours": 1,
        "validation_target_start": VALIDATION, "holdout_target_start": HOLDOUT,
        "fit_rows": int(fit.sum()), "validation_rows": int(valid.sum()), "holdout_rows": int(test.sum()),
        "selected": selected, "validation_mae": scores, "best_iterations": iterations,
        "holdout_mae": float(mean_absolute_error(target[test], estimates)),
        "holdout_rmse": float(root_mean_squared_error(target[test], estimates)),
        "holdout_persistence_mae": float(mean_absolute_error(target[test], persistence_test)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--rounds", type=int, default=220)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(replay(args.archive, args.rounds, args.threads), indent=2, allow_nan=False))
