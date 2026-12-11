"""Replay the final 28 days of the two completed Kaggle M5 competitions."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from studio.forecast import (
    ES_BU,
    baseline_predictions,
    es_bu_predictions,
    seasonal_mean_predictions,
)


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


def wis(forecast, actual, scale, weights, quantiles=None):
    """Weighted Interval Score (Bracher et al. 2021) with a business-legible decomposition.

    WIS = (w0*|y - m| + sum_k wk*IS_k) / (K + 1/2) with w0 = 1/2, wk = alpha_k/2 over
    the K symmetric quantile pairs (q_{alpha/2}, q_{1-alpha/2}) plus the median term,
    where the interval score IS_k = (u - l) + (2/alpha_k)*(l - y)*1{y < l} +
    (2/alpha_k)*(y - u)*1{y > u}; it approaches the CRPS as K grows (K = 11 intervals
    in Bracher et al.'s design). On a fully symmetric grid the weighted interval
    scores telescope into the pinball identity wk*IS_k = rho_{alpha/2}(l) +
    rho_{1-alpha/2}(u), so WIS = 2 x mean pinball EXACTLY — the same ordering as
    wspl (documented here, and asserted at replay time). The per-level output
    decomposes each score into:

    - sharpness: the weighted interval widths (a pure spread penalty — the only
      term that stays nonzero when every interval contains its actual);
    - overprediction: observations below the lower bounds — forecasts too high
      (Bracher et al. naming: the model over-predicted);
    - underprediction: observations above the upper bounds — forecasts too low;
    - median_error: the absolute median-term contribution |y - m|/2.

    Unsymmetric or unpaired quantile sets never crash: the score falls back to
    mean-pinball x 2 over the provided levels with a documented note and no
    decomposition. `quantiles` overrides the M5 grid (e.g. a paired subset).
    """
    levels = QUANTILES if quantiles is None else np.asarray(quantiles, dtype=np.float64)
    values = np.asarray(forecast, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] != len(levels):
        raise ValueError("wis expects a (quantiles, series, horizons) forecast array")
    levels = [float(level) for level in levels]

    # Pair symmetric levels deterministically (ascending lower level; first unused
    # mirror within 1e-9). The median is the level closest to 0.5 (exact within 1e-9).
    median_index = None
    for index, level in enumerate(levels):
        if abs(level - 0.5) <= 1e-9 and (median_index is None or abs(level - 0.5) < abs(levels[median_index] - 0.5)):
            median_index = index
    used = {median_index} if median_index is not None else set()
    pairs: list[tuple[int, int, float]] = []
    for index, level in sorted(enumerate(levels), key=lambda item: (item[1], item[0])):
        if index in used or level >= 0.5 - 1e-9:
            continue
        for mirror, mirror_level in enumerate(levels):
            if mirror not in used and abs(mirror_level - (1.0 - level)) <= 1e-9:
                pairs.append((index, mirror, 2.0 * level))
                used.add(index)
                used.add(mirror)
                break
    unpaired = [levels[index] for index in range(len(levels)) if index not in used]
    symmetric_grid = not unpaired and median_index is not None

    result: dict
    if symmetric_grid:
        denominator = len(pairs) + 0.5
        sharpness = np.zeros(values.shape[1:], dtype=np.float64)
        overprediction = np.zeros(values.shape[1:], dtype=np.float64)
        underprediction = np.zeros(values.shape[1:], dtype=np.float64)
        for lower_index, upper_index, alpha in pairs:
            lower, upper = values[lower_index], values[upper_index]
            sharpness += (alpha / 2.0) * (upper - lower)
            # (alpha/2) * (2/alpha) = 1: the weighted exceedance penalties are raw gaps.
            overprediction += np.clip(lower - actual, 0.0, None)
            underprediction += np.clip(actual - upper, 0.0, None)
        median_error = 0.5 * np.abs(actual - values[median_index])
        numerator = sharpness + overprediction + underprediction + median_error
        with np.errstate(divide="ignore", invalid="ignore"):
            result = score_by_level(numerator.mean(axis=1) / denominator / scale, weights)
            result["decomposition"] = {
                "sharpness": score_by_level(sharpness.mean(axis=1) / denominator / scale, weights),
                "overprediction": score_by_level(overprediction.mean(axis=1) / denominator / scale, weights),
                "underprediction": score_by_level(underprediction.mean(axis=1) / denominator / scale, weights),
                "median_error": score_by_level(median_error.mean(axis=1) / denominator / scale, weights),
            }
        result["mode"] = "symmetric_intervals"
        result["interval_pair_count"] = len(pairs)
    else:
        residual = actual[np.newaxis, :, :] - values
        quantile_columns = np.asarray(levels)[:, np.newaxis, np.newaxis]
        loss = np.maximum(quantile_columns * residual, (quantile_columns - 1.0) * residual)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = score_by_level(2.0 * loss.mean(axis=(0, 2)) / scale, weights)
        result["mode"] = "mean_pinball_x2_fallback"
        result["decomposition"] = None
        result["fallback_reason"] = "no median level" if median_index is None else "unpaired quantile set"
        result["unpaired_quantiles"] = sorted(unpaired)
    return result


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
        # Wave 1 (Item 1): ES_bu — SES fitted per bottom-level series, rolled
        # upward through aggregate() at scoring time (M5: only 7.5% of the 5,507
        # Accuracy teams beat this benchmark — the bar every model must clear).
        forecasts[ES_BU] = es_bu_predictions(history, HORIZON)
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
    winner_uncertainty = uncertainty_predictions(uncertainty_path, hierarchy.index)
    uncertainty_replay = wspl(winner_uncertainty, actual, absolute_scale, weights)
    np.testing.assert_allclose(uncertainty_replay["overall"], uncertainty_winner["overall"], atol=1e-5)
    # Wave 1 (Item 4): WIS (Bracher et al. 2021) with the sharpness/over-/under-
    # prediction decomposition. On the symmetric 9-quantile grid WIS = 2 x mean
    # pinball exactly (the pinball identity w_k*IS_k = rho_{alpha/2} + rho_{1-alpha/2}),
    # so the winner-validation pattern extends: the published uncertainty winner
    # must beat the empirical quantile baseline under WIS with the same ordering
    # it shows under WSPL.
    uncertainty_wis = {
        "empirical_weekday_quantiles_8_weeks": wis(empirical, actual, absolute_scale, weights),
        "winner_Everyday_Low_SPLices": wis(winner_uncertainty, actual, absolute_scale, weights),
    }
    assert (
        uncertainty_wis["winner_Everyday_Low_SPLices"]["overall"]
        < uncertainty_wis["empirical_weekday_quantiles_8_weeks"]["overall"]
    ), "the published uncertainty winner must beat the empirical baseline under WIS too"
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
        "uncertainty_wis": uncertainty_wis,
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
