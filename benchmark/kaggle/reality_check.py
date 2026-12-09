"""Score 100 real-data cases from three completed Kaggle competitions."""

import argparse
import json
import platform
import statistics
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from benchmark.kaggle import m5_replay, ncaa_replay
from studio.forecast import baseline_predictions, seasonal_mean_predictions


LAST_TRAIN_DAY = 1941
HORIZON = m5_replay.HORIZON
HISTORICAL_ORIGINS = range(LAST_TRAIN_DAY - 29 * HORIZON, LAST_TRAIN_DAY, HORIZON)
NCAA_SEASONS = [season for season in range(2005, 2026) if season != 2020]


def case(case_id, group, metric, model, loss, reference, reference_loss, **details):
    loss, reference_loss = float(loss), float(reference_loss)
    if not np.isfinite((loss, reference_loss)).all():
        raise ValueError(f"Nonfinite loss in {case_id}")
    return {
        "id": case_id, "group": group, "metric": metric, "model": model, "loss": loss,
        "reference": reference, "reference_loss": reference_loss,
        "difference": loss - reference_loss, **details,
    }


def official_scores(replayed):
    comparisons = [
        ("accuracy", "WRMSSE", "seasonal_naive", "winner_YJ_STU", "accuracy_wrmsse"),
        ("uncertainty", "WSPL", "empirical_weekday_quantiles_8_weeks",
         "winner_Everyday_Low_SPLices", "uncertainty_wspl"),
    ]
    output = []
    for track, metric, model, winner, key in comparisons:
        results = replayed[key]
        candidate_scores = {"overall": results[model]["overall"], **results[model]["levels"]}
        winner_scores = {"overall": results[winner]["overall"], **results[winner]["levels"]}
        for scope, loss in candidate_scores.items():
            output.append(case(
                f"m5-{track}-official-{scope}", f"m5_{track}_official", metric, model, loss,
                winner, winner_scores[scope], scope=scope, test_days=replayed["test_days"],
                comparison="same_holdout_winning_predictions",
            ))
    return output


def origin_weights(dollars, categories, hierarchy_index, eligible):
    original = m5_replay.aggregate(dollars, categories).iloc[:, 0].reindex(hierarchy_index)
    kept = original.where(eligible, 0)
    original_total = original.groupby(level=0).transform("sum")
    eligible_total = kept.groupby(level=0).transform("sum")
    if (eligible_total <= 0).any() or (original_total <= 0).any():
        raise ValueError("Historical window has an aggregation level with no eligible sales")
    dropped_share = 1 - eligible_total / original_total
    return kept / eligible_total, float(dropped_share.max())


def historical_cases(archive_path):
    days = [f"d_{day}" for day in range(1, LAST_TRAIN_DAY + 1)]
    columns = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
    with ZipFile(archive_path) as archive:
        sales = m5_replay.read_csv(archive, "sales_train_evaluation.csv", dtype=dict.fromkeys(days, "float32"))
        calendar = m5_replay.read_csv(archive, "calendar.csv")
        prices = m5_replay.read_csv(archive, "sell_prices.csv")
    dates = pd.to_datetime(calendar["date"])
    if not (dates.diff().iloc[1:] == pd.Timedelta(days=1)).all():
        raise ValueError("The sales day mapping requires a continuous, ordered calendar")
    categories = sales[columns].assign(total="Total")
    sales = sales[days].to_numpy()
    hierarchy = m5_replay.aggregate(sales, categories)
    price_table = prices.pivot(index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price")
    price_table = price_table.reindex(pd.MultiIndex.from_frame(categories[["store_id", "item_id"]]))
    output = []

    for origin in HISTORICAL_ORIGINS:
        history = hierarchy.iloc[:, :origin].to_numpy()
        squared_scale, absolute_scale = m5_replay.scales(history)
        eligible = (squared_scale > 0) & (absolute_scale > 0)
        trailing_sales = sales[:, origin - HORIZON:origin]
        weeks = calendar["wm_yr_wk"].iloc[origin - HORIZON:origin].tolist()
        trailing_prices = price_table[weeks].to_numpy()
        if np.any((trailing_sales > 0) & ~np.isfinite(trailing_prices)):
            raise ValueError(f"Missing historical price for sold product before day {origin}")
        dollars = (trailing_sales * np.nan_to_num(trailing_prices)).sum(axis=1)
        weights, max_weight_dropped = origin_weights(dollars, categories, hierarchy.index, eligible)

        seasonal = np.asarray(baseline_predictions(history[:, -7:].T, HORIZON)["seasonal_naive"]).T
        recent_mean = np.asarray(seasonal_mean_predictions(history[:, -28:].T, 7, HORIZON)).T
        quantiles = np.quantile(history[:, -56:].reshape(len(hierarchy), 8, 7), m5_replay.QUANTILES, axis=1)
        empirical = np.tile(quantiles, (1, 1, 4))
        actual = hierarchy.iloc[:, origin:origin + HORIZON].to_numpy()
        common = {
            "test_days": [origin + 1, origin + HORIZON], "comparison": "fixed_baseline",
            "positive_weight_series": int((weights > 0).sum()),
            "max_level_weight_dropped": max_weight_dropped,
        }
        output.extend([
            case(f"m5-accuracy-origin-{origin}", "m5_accuracy_historical", "WRMSSE",
                 "seasonal_naive", m5_replay.wrmsse(seasonal, actual, squared_scale, weights)["overall"],
                 "four_week_weekday_mean",
                 m5_replay.wrmsse(recent_mean, actual, squared_scale, weights)["overall"], **common),
            case(f"m5-uncertainty-origin-{origin}", "m5_uncertainty_historical", "WSPL",
                 "empirical_weekday_quantiles_8_weeks",
                 m5_replay.wspl(empirical, actual, absolute_scale, weights)["overall"],
                 "seasonal_naive_repeated_at_all_quantiles",
                 m5_replay.wspl(seasonal, actual, absolute_scale, weights)["overall"], **common),
        ])
    return output


def basketball_cases(archive_path):
    output = []
    with ZipFile(archive_path) as archive:
        for prefix, league in [("M", "men"), ("W", "women")]:
            rows = ncaa_replay.league_rows(archive, prefix)
            for season in NCAA_SEASONS:
                manifest, report, test = ncaa_replay.evaluate_season(rows, league, season)
                actual = np.array([int(row["lower_id_won"]) for row in test])
                seed_delta = np.array([row["seed_delta"] for row in test])
                seed_predictions = 1 / (1 + np.exp(seed_delta / 5))
                output.append(case(
                    f"ncaa-{league}-{season}", f"ncaa_{league}_replay", "Brier",
                    report["selected"], report["test"]["scores"]["brier"], "fixed_seed_logistic",
                    np.square(seed_predictions - actual).mean(), season=season, games=len(test),
                    train_games=len(manifest.train_indices), comparison="fixed_baseline",
                    manifest_hash=report["manifest_hash"],
                    prediction_hash=report["test"]["prediction_hash"],
                ))
    return output


def summarize(cases):
    groups = {}
    for group in sorted({item["group"] for item in cases}):
        selected = [item for item in cases if item["group"] == group]
        differences = [item["difference"] for item in selected]
        groups[group] = {
            "cases": len(selected), "lower_loss": sum(delta < 0 for delta in differences),
            "equal_loss": sum(delta == 0 for delta in differences),
            "higher_loss": sum(delta > 0 for delta in differences),
            "median_loss": statistics.median(item["loss"] for item in selected),
            "median_reference_loss": statistics.median(item["reference_loss"] for item in selected),
            "median_paired_difference": statistics.median(differences),
        }
    return groups


def run(inputs):
    m5 = m5_replay.replay(
        inputs / "m5.zip", inputs / "accuracy-winner.zip", inputs / "official.xlsx",
        inputs / "uncertainty-winner.csv",
    )
    winner_scores = official_scores(m5)
    cases = [item for item in winner_scores if item["scope"] == "overall"]
    print(f"Scored {len(cases)} official M5 cases", file=sys.stderr, flush=True)
    cases.extend(historical_cases(inputs / "m5.zip"))
    print(f"Scored {len(cases)} cases after historical M5", file=sys.stderr, flush=True)
    cases.extend(basketball_cases(inputs / "ncaa.zip"))
    if len(cases) != 100 or len({item["id"] for item in cases}) != 100:
        raise ValueError("Expected 100 uniquely identified scoring cases")

    ncaa_final = [item for item in cases if item.get("season") == 2025]
    final_games = sum(item["games"] for item in ncaa_final)
    return {
        "cases_scored": len(cases), "unique_competitions": 3, "dataset_families": 2,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "inputs_sha256": {**m5["inputs_sha256"], "ncaa.zip": m5_replay.file_digest(inputs / "ncaa.zip")},
        "comparison_types": dict(Counter(item["comparison"] for item in cases)),
        "groups": summarize(cases),
        "official_m5_level_breakdown": [item for item in winner_scores if item["scope"] != "overall"],
        "ncaa_2025_reference": {
            "games": final_games,
            "brier_all_games": sum(item["loss"] * item["games"] for item in ncaa_final) / final_games,
            "winner_private_brier": 0.10411, "private_scoring_subset_confirmed": False,
        },
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_directory", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.data_directory), indent=2, allow_nan=False))
