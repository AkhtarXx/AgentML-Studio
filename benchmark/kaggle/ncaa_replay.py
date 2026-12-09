"""Use the Studio logistic baseline for the 2025 NCAA tournament replay."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd

from libs.harness_core.training_split import build_split_manifest
from studio.trainer import TrainingConfig, train_baseline, verify_training_run


FIRST_SEASON, TEST_SEASON = 2003, 2025
FEATURES = ["seed_delta", "win_rate_delta", "margin_delta"]


def read_csv(archive, filename):
    matches = [name for name in archive.namelist() if PurePosixPath(name).name == filename]
    if len(matches) != 1:
        raise ValueError(f"Expected one {filename} in the archive")
    with archive.open(matches[0]) as stream:
        return pd.read_csv(stream)


def league_rows(archive, prefix):
    regular = read_csv(archive, prefix + "RegularSeasonCompactResults.csv")
    tournament = read_csv(archive, prefix + "NCAATourneyCompactResults.csv")
    seeds = read_csv(archive, prefix + "NCAATourneySeeds.csv")
    # Enforce per-season cutoffs including the NCAA play-in games. Same-day regular
    # season rows are excluded because they are not needed for the pre-event forecast.
    start = tournament.groupby("Season")["DayNum"].min()
    regular = regular[regular["DayNum"] < regular["Season"].map(start)]
    wins = regular[["Season", "WTeamID"]].rename(columns={"WTeamID": "team"})
    losses = regular[["Season", "LTeamID"]].rename(columns={"LTeamID": "team"})
    margins = regular["WScore"] - regular["LScore"]
    game_log = pd.concat([wins.assign(win=1, margin=margins), losses.assign(win=0, margin=-margins)])
    form = game_log.groupby(["Season", "team"]).mean()
    seeds["seed"] = seeds["Seed"].str[1:3].astype(int)
    seed_by_team = seeds.rename(columns={"TeamID": "team"}).set_index(["Season", "team"])["seed"]
    profiles = form.join(seed_by_team, validate="one_to_one")

    rows = []
    tournament = tournament[tournament["Season"].between(FIRST_SEASON, TEST_SEASON)]
    for game in tournament.itertuples(index=False):
        low, high = sorted([game.WTeamID, game.LTeamID])
        left = profiles.loc[(game.Season, low), :]
        right = profiles.loc[(game.Season, high), :]
        if left.isna().any() or right.isna().any():
            raise ValueError(f"Missing pre-tournament features for {game.Season}_{low}_{high}")
        rows.append({
            "season_date": f"{game.Season}-01-01",
            "seed_delta": float(left["seed"] - right["seed"]),
            "win_rate_delta": float(left["win"] - right["win"]),
            "margin_delta": float(left["margin"] - right["margin"]),
            "lower_id_won": str(int(low == game.WTeamID)),
        })
    return rows


def evaluate_season(rows, league, season):
    cutoff = f"{season}-01-01"
    available_rows = [row for row in rows if row["season_date"] <= cutoff]
    manifest = build_split_manifest(
        f"ncaa_{league}", 1, available_rows, target="lower_id_won",
        time_column="season_date", cutoff=cutoff,
    )
    config = TrainingConfig(task="classification", features=FEATURES, budget_seconds=60)
    report = train_baseline(available_rows, manifest, config)
    verify_training_run(available_rows, manifest, report)
    return manifest, report, [available_rows[i] for i in manifest.test_indices]


def replay(data):
    output = {}
    total_squared_error = 0.0
    total_games = 0
    with ZipFile(data) as archive:
        for prefix, league in [("M", "men"), ("W", "women")]:
            rows = league_rows(archive, prefix)
            manifest, report, _ = evaluate_season(rows, league, TEST_SEASON)
            support = report["test"]["support"]
            if support != 67:
                raise ValueError(f"Expected all 67 games including play-ins for {league}, got {support}")
            brier = report["test"]["scores"]["brier"]
            output[league] = {
                "model": report["selected"], "brier": brier, "games": support,
                "train_games": len(manifest.train_indices),
                "manifest_hash": report["manifest_hash"],
                "prediction_hash": report["test"]["prediction_hash"],
            }
            total_games += support
            total_squared_error += support * brier
    with data.open("rb") as stream:
        archive_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "test_season": TEST_SEASON,
        "input_sha256": archive_sha256,
        "features": FEATURES,
        "combined_brier": total_squared_error / total_games,
        "combined_games": total_games,
        "kaggle_private_winner_reference": {"name": "mohammad odeh", "brier": 0.10411},
        "private_scoring_subset_confirmed": False,
        "leagues": output,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.data_archive), indent=2))
