"""Compare causal sensor histories on NASA C-MAPSS run-to-failure trajectories."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from studio.sequence_features import OperatingRegimeScaler, causal_history


SOURCE = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
SETTINGS = ["setting_1", "setting_2", "setting_3"]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]


def read_trajectories(archive, member):
    with archive.open(member) as stream:
        frame = pd.read_csv(stream, sep=r"\s+", header=None)
    if frame.shape[1] != len(COLUMNS):
        raise ValueError(f"Unexpected NASA trajectory schema in {member}")
    frame.columns = COLUMNS
    return frame.sort_values(["unit", "cycle"], ignore_index=True)


def features(frame):
    group = frame.unit.to_numpy()
    cycle = frame.cycle.to_numpy()
    starts = np.r_[True, group[1:] != group[:-1]]
    if (cycle[starts] != 1).any() or (np.diff(cycle)[~starts[1:]] != 1).any():
        raise ValueError("C-MAPSS trajectories must contain consecutive cycles starting at one")
    raw = frame.drop(columns="unit").astype("float32")
    history = {}
    for sensor in SENSORS:
        summaries = causal_history(cycle, raw[sensor], starts, lags=(1, 5, 15))
        history.update({f"{sensor}_{key}": values for key, values in summaries.items()
                        if key.startswith(("lag_", "change_"))})
        history[f"{sensor}_running_mean"] = np.divide(
            summaries["integral"], summaries["integrated_duration"],
            out=raw[sensor].to_numpy(copy=True), where=summaries["integrated_duration"] > 0,
        )
    return raw, pd.concat([raw, pd.DataFrame(history, index=raw.index)], axis=1)


def normalized_history(frame, scaler):
    normalized = scaler.transform(frame[SETTINGS], frame[SENSORS])
    adjusted = frame.assign(**dict(zip(SENSORS, normalized.T)))
    return features(adjusted)[1]


def evaluate(archive, subset, rounds, threads, regime_normalization):
    import lightgbm as lgb
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error
    from sklearn.model_selection import GroupKFold

    train = read_trajectories(archive, f"train_{subset}.txt")
    test = read_trajectories(archive, f"test_{subset}.txt")
    with archive.open(f"RUL_{subset}.txt") as stream:
        truth = np.loadtxt(stream)
    prediction_rows = np.flatnonzero(~test.unit.duplicated(keep="last").to_numpy())
    if len(prediction_rows) != len(truth) or not np.array_equal(test.unit.iloc[prediction_rows], np.arange(1, len(truth) + 1)):
        raise ValueError(f"NASA reference targets do not align to the final cycle of each unit in {subset}")

    last_cycle = train.groupby("unit").cycle.transform("max").to_numpy()
    cycles = train.cycle.to_numpy()
    target = last_cycle - cycles
    # Observe several prefixes per held-out engine instead of scoring only the failure cycle.
    cutoff = np.any(cycles[:, None] == np.ceil(last_cycle[:, None] * [.35, .55, .75, .90]), axis=1)
    raw, history = features(train)
    test_raw, test_history = features(test)
    candidates = {"snapshot": raw, "causal_history": history}
    use_regimes = regime_normalization and subset in {"FD002", "FD004"}
    regime_candidate = "regime_normalized_history"
    splits = list(GroupKFold(n_splits=4).split(train, groups=train.unit))

    def learner():
        return lgb.LGBMRegressor(n_estimators=rounds, num_leaves=31, learning_rate=.06, min_child_samples=30,
                                 verbosity=-1, n_jobs=threads, deterministic=True, force_col_wise=True,
                                 random_state=42)

    errors = {"training_median": [], **{name: [] for name in candidates}}
    if use_regimes:
        errors[regime_candidate] = []
    for fit, validation in splits:
        valid = validation[cutoff[validation]]
        errors["training_median"].extend(target[valid] - np.median(target[fit]))
        for name, matrix in candidates.items():
            result = learner().fit(matrix.iloc[fit], target[fit])
            errors[name].extend(target[valid] - result.predict(matrix.iloc[valid]))
        if use_regimes:
            scaler = OperatingRegimeScaler(train.iloc[fit][SETTINGS], train.iloc[fit][SENSORS], regimes=6)
            matrix = normalized_history(train, scaler)
            result = learner().fit(matrix.iloc[fit], target[fit])
            errors[regime_candidate].extend(target[valid] - result.predict(matrix.iloc[valid]))
    scores = {name: float(np.sqrt(np.mean(np.square(values)))) for name, values in errors.items()}
    selected = min(scores, key=scores.get)
    if selected == "training_median":
        estimates = np.full(len(truth), np.median(target))
    else:
        if selected == regime_candidate:
            scaler = OperatingRegimeScaler(train[SETTINGS], train[SENSORS], regimes=6)
            matrix = normalized_history(train, scaler)
            inference = normalized_history(test, scaler)
        else:
            matrix = candidates[selected]
            inference = test_raw if selected == "snapshot" else test_history
        final = learner().fit(matrix, target)
        estimates = np.maximum(final.predict(inference.iloc[prediction_rows]), 0)
    return {
        "subset": subset, "training_rows": len(train), "prediction_rows": len(test),
        "fit_units": train.unit.nunique(), "holdout_units": len(truth),
        "history_feature_count": history.shape[1], "validation_prefixes": int(cutoff.sum()),
        "validation_rmse": scores, "selected": selected,
        "official_test_rmse": float(root_mean_squared_error(truth, estimates)),
        "official_test_mae": float(mean_absolute_error(truth, estimates)),
        "official_test_median_baseline_rmse": float(root_mean_squared_error(truth, np.full(len(truth), np.median(target)))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--subsets", nargs="+", choices=SUBSETS, default=SUBSETS)
    parser.add_argument("--rounds", type=int, default=150)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--no-regime-normalization", action="store_true")
    args = parser.parse_args()
    with args.archive.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    with ZipFile(args.archive) as archive:
        results = [evaluate(archive, subset, args.rounds, args.threads, not args.no_regime_normalization)
                   for subset in args.subsets]
    print(json.dumps({"dataset": "NASA C-MAPSS", "source": SOURCE, "archive_sha256": sha256,
                      "rounds": args.rounds, "results": results}, indent=2, allow_nan=False))
