"""Replay the final 28 days of the two completed Kaggle M5 competitions."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from studio.forecast import baseline_predictions, seasonal_mean_predictions


LEVELS = [
    ["total"], ["state_id"], ["store_id"], ["cat_id"], ["dept_id"],
    ["state_id", "cat_id"], ["state_id", "dept_id"], ["store_id", "cat_id"],
    ["store_id", "dept_id"], ["item_id"], ["state_id", "item_id"],
    ["item_id", "store_id"],
]
HORIZON = 28
QUANTILES = np.array([0.005, 0.025, 0.165, 0.250, 0.500, 0.750, 0.835, 0.975, 0.995])
KEYS = ["Level_id", "Agg_Level_1", "Agg_Level_2"]
FORECAST_COLUMNS = [f"F{i}" for i in range(1, HORIZON + 1)]


def aggregate(values, categories):
    frame = pd.concat([categories, pd.DataFrame(values)], axis=1)
    parts = []
    for level, keys in enumerate(LEVELS, start=1):
        grouped = frame.groupby(keys, observed=True, sort=True).sum(numeric_only=True)
        index = grouped.index.to_frame(index=False)
        index.columns = KEYS[1:len(keys) + 1]
        index.insert(0, KEYS[0], f"Level{level}")
        if len(keys) == 1:
            index[KEYS[2]] = "X"
        grouped.index = pd.MultiIndex.from_frame(index)
        parts.append(grouped)
    return pd.concat(parts)


def read_csv(archive, name, **kwargs):
    with archive.open(name) as stream:
        return pd.read_csv(stream, **kwargs)


def scales(history):
    # The official scales start at the first sale and exclude the leading zeros.
    changes = np.diff(history, axis=1, prepend=history[:, :1])
    active = np.cumsum(history > 0, axis=1) > 0
    changes[:, 1:] *= active[:, :-1]
    count = active[:, :-1].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.square(changes, dtype=np.float64).sum(axis=1) / count, (
            np.abs(changes).sum(axis=1, dtype=np.float64) / count
        )


def score_by_level(values, weights):
    if not np.isfinite(values[weights > 0]).all():
        raise ValueError("A positive-weight series has an invalid score")
    result = (pd.Series(np.where(weights > 0, values, 0) * weights, index=weights.index)
              .groupby(level=0, sort=False).sum())
    return {"overall": float(result.mean()), "levels": result.to_dict()}


def wrmsse(forecast, actual, scale, weights):
    with np.errstate(divide="ignore", invalid="ignore"):
        per_series = np.sqrt(np.square(forecast - actual).mean(axis=1) / scale)
    return score_by_level(per_series, weights)


def wspl(forecast, actual, scale, weights):
    residual = actual[np.newaxis, :, :] - forecast
    quantiles = QUANTILES[:, np.newaxis, np.newaxis]
    loss = np.maximum(quantiles * residual, (quantiles - 1) * residual)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_series = loss.mean(axis=(0, 2)) / scale
    return score_by_level(per_series, weights)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def published_winner(path, sheet):
    row = pd.read_excel(path, sheet_name=sheet, header=None, skiprows=2, nrows=1).iloc[0]
    if row.iloc[26] != 1:
        raise ValueError(f"Expected rank 1 as the first competitor in {sheet}")
    return {"name": str(row.iloc[0]), "overall": float(row.iloc[13])}


def uncertainty_predictions(path, index):
    frames = []
    for chunk in pd.read_csv(path, chunksize=50_000):
        frames.append(chunk[chunk["id"].str.endswith("_evaluation")])
    published = pd.concat(frames).set_index("id", verify_integrity=True)
    prefixes = [f"{first}_{second}" for _, first, second in index]
    predictions = np.stack([
        published.reindex([f"{prefix}_{quantile:.3f}_evaluation" for prefix in prefixes])[
            FORECAST_COLUMNS
        ].to_numpy()
        for quantile in QUANTILES
    ])
    if predictions.shape != (len(QUANTILES), len(index), HORIZON) or not np.isfinite(predictions).all():
        raise ValueError("The uncertainty winner must cover all series and quantiles")
    return predictions


def replay(data_path, winner_path, official_path, uncertainty_path):
    with ZipFile(data_path) as data, ZipFile(winner_path) as winner:
        history_days = [f"d_{i}" for i in range(1, 1942)]
        test_days = [f"d_{i}" for i in range(1942, 1970)]
        category_columns = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
        train = read_csv(data, "sales_train_evaluation.csv", dtype=dict.fromkeys(history_days, "float32"))
        categories = train[category_columns].assign(total="Total")
        history = train[history_days].to_numpy()
        ids = train["item_id"] + "_" + train["store_id"] + "_evaluation"
        forecasts = baseline_predictions(history[:, -7:].T, HORIZON)
        forecasts["four_week_weekday_mean"] = seasonal_mean_predictions(history[:, -28:].T, 7, HORIZON)
        hierarchy = aggregate(history, categories)
        squared_scale, absolute_scale = scales(hierarchy.to_numpy())
        weekly_history = hierarchy.iloc[:, -56:].to_numpy().reshape(len(hierarchy), 8, 7)
        # Uncertainty task adapter: an empirical distribution per weekday for each series.
        weekday_quantiles = np.quantile(weekly_history, QUANTILES, axis=1)
        empirical = np.tile(weekday_quantiles, (1, 1, 4))

        # Model forecasts are complete before reading final-period targets or winner predictions.
        test = read_csv(data, "sales_test_evaluation.csv")
        test = test.set_index(category_columns).reindex(pd.MultiIndex.from_frame(categories[category_columns]))
        winner_rows = read_csv(winner, winner.namelist()[0]).set_index("id").reindex(ids)
        winner_predictions = winner_rows[FORECAST_COLUMNS].to_numpy()
        if test[test_days].isna().any().any() or not np.isfinite(winner_predictions).all():
            raise ValueError("The released actuals and winner must cover every bottom-level series")
        actual = aggregate(test[test_days].to_numpy(), categories).to_numpy()
        weights = read_csv(data, "weights_evaluation.csv").set_index(KEYS)["weight"].reindex(hierarchy.index)
        if len(weights) != 42_840 or weights.isna().any():
            raise ValueError("Official weights must cover all 42,840 series")
        np.testing.assert_allclose(weights.groupby(level=0).sum(), 1, rtol=1e-5)

    accuracy = {
        method: wrmsse(aggregate(np.asarray(p).T, categories).to_numpy(), actual, squared_scale, weights)
        for method, p in forecasts.items()
    }
    accuracy["winner_YJ_STU"] = wrmsse(
        aggregate(winner_predictions, categories).to_numpy(), actual, squared_scale, weights
    )
    accuracy_winner = published_winner(official_path, "Accuracy-Top50 (AL)")
    uncertainty_winner = published_winner(official_path, "Uncertainty-Top50 (AL)")
    np.testing.assert_allclose(accuracy["winner_YJ_STU"]["overall"], accuracy_winner["overall"], atol=1e-5)
    uncertainty_replay = wspl(
        uncertainty_predictions(uncertainty_path, hierarchy.index), actual, absolute_scale, weights
    )
    np.testing.assert_allclose(uncertainty_replay["overall"], uncertainty_winner["overall"], atol=1e-5)
    return {
        "train_last_day": 1941,
        "test_days": [1942, 1969],
        "bottom_series": len(ids),
        "scored_series": len(weights),
        "inputs_sha256": {
            path.name: file_digest(path)
            for path in (data_path, winner_path, official_path, uncertainty_path)
        },
        "accuracy_wrmsse": accuracy,
        "accuracy_published_winner": accuracy_winner,
        "uncertainty_published_winner": uncertainty_winner,
        "uncertainty_wspl": {
            "empirical_weekday_quantiles_8_weeks": wspl(empirical, actual, absolute_scale, weights),
            "winner_Everyday_Low_SPLices": uncertainty_replay,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_directory", type=Path)
    args = parser.parse_args()
    inputs = args.data_directory
    results = replay(
        inputs / "m5.zip", inputs / "accuracy-winner.zip", inputs / "official.xlsx",
        inputs / "uncertainty-winner.csv",
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
