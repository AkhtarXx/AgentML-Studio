"""Replay masked MAE on held-out artificial-lung sequences."""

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
from studio.sequence_features import causal_history


TASK = "ventilator-pressure-prediction"
DTYPES = {"id": "int32", "breath_id": "int32", "R": "int16", "C": "int16",
          "u_in": "float32", "u_out": "int8", "time_step": "float64", "pressure": "float32"}
STATIC = ["R", "C", "time_step", "u_in"]


def breath_blocks(frame):
    groups = frame.breath_id.to_numpy()
    if not len(groups):
        raise ValueError("Expected at least one complete breath")
    starts = np.r_[True, groups[1:] != groups[:-1]]
    keys = groups[starts]
    if len(np.unique(keys)) != len(keys) or not np.all(np.diff(np.r_[np.flatnonzero(starts), len(groups)]) == 80):
        raise ValueError("Expected one contiguous block of 80 rows per breath")
    if not frame.u_out.isin([0, 1]).all() or not frame.R.gt(0).all() or not frame.C.gt(0).all():
        raise ValueError("Invalid phase mask, resistance or compliance")
    return starts, keys


def features(frame, starts, name):
    raw = frame[STATIC].astype("float32")
    if name == "snapshot":
        return raw
    summary = causal_history(frame.time_step, frame.u_in, starts)
    frame_history = pd.DataFrame(summary, index=frame.index)
    frame_history["valve_integral_per_compliance"] = frame_history.integral / raw.C
    frame_history["valve_input_times_resistance"] = raw.u_in * raw.R
    return pd.concat([raw, frame_history], axis=1)


def replay(checkout, data, output, rounds, threads):
    import lightgbm as lgb
    from sklearn.metrics import mean_absolute_error

    start = time.monotonic()
    board = Path("mlebench") / "competitions" / TASK / "leaderboard.csv"
    pointer = subprocess.check_output(["git", "show", f"{PIN}:{board.as_posix()}"], cwd=checkout, text=True)
    expected = next(line.removeprefix("oid sha256:") for line in pointer.splitlines() if line.startswith("oid sha256:"))
    with (checkout / board).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Fetch the pinned leaderboard before grading")
    public = data / TASK / "prepared" / "public"
    train = pd.read_csv(public / "train.csv", dtype=DTYPES)
    test = pd.read_csv(public / "test.csv", dtype=DTYPES)
    sample = pd.read_csv(public / "sample_submission.csv", dtype={"id": "int32"})
    if not test.id.equals(sample.id) or not sample.id.is_unique:
        raise ValueError("Holdout IDs must be unique and match the published submission order")
    starts, train_keys = breath_blocks(train)
    test_starts, holdout_keys = breath_blocks(test)
    if np.intersect1d(train_keys, holdout_keys).size:
        raise ValueError("Breath IDs overlap between training and holdout")
    group_order = np.random.default_rng(42).permutation(len(train_keys))
    n_valid = round(.10 * len(train_keys))
    fit_groups = np.ones(len(train_keys), dtype=bool)
    fit_groups[group_order[:n_valid]] = False
    fit_partition = np.repeat(fit_groups, 80)
    scored = train.u_out.eq(0).to_numpy()
    fit = scored & fit_partition
    valid = scored & ~fit_partition
    pressure = train.pop("pressure").to_numpy(copy=True)
    if not np.isfinite(pressure[scored]).all():
        raise ValueError("Scored training pressures must be finite")
    baseline = float(np.median(pressure[fit]))
    scores = {"training_median": float(mean_absolute_error(pressure[valid], np.full(valid.sum(), baseline)))}
    iterations = {}

    def model(iterations):
        return lgb.LGBMRegressor(objective="regression_l1", n_estimators=iterations, learning_rate=.08,
                                 num_leaves=63, min_child_samples=70, n_jobs=threads,
                                 random_state=42, deterministic=True, force_col_wise=True, verbosity=-1)

    for name in ("snapshot", "causal_history"):
        matrix = features(train, starts, name)
        fit_values = matrix.loc[fit]
        valid_values = matrix.loc[valid]
        estimator = model(rounds).fit(fit_values, pressure[fit],
                                      eval_set=[(valid_values, pressure[valid])], eval_metric="l1",
                                      callbacks=[lgb.early_stopping(20, first_metric_only=True, verbose=False)])
        scores[name] = float(mean_absolute_error(pressure[valid], estimator.predict(valid_values)))
        iterations[name] = int(estimator.best_iteration_)
        print(f"{name} masked validation MAE {scores[name]:.6f}", file=sys.stderr, flush=True)
        del matrix, fit_values, valid_values, estimator
    selected = min(scores, key=scores.get)
    if selected == "training_median":
        estimates = np.full(len(test), np.median(pressure[scored]))
    else:
        final = model(iterations[selected]).fit(features(train, starts, selected).loc[scored], pressure[scored])
        estimates = final.predict(features(test, test_starts, selected))
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    sample.assign(pressure=estimates).to_csv(submission, index=False)
    official = grade(checkout, data, submission, TASK)
    with submission.open("rb") as stream:
        submission_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "competition": TASK, "mle_bench_commit": PIN, "selected": selected,
        "training_rows": len(train), "holdout_rows": len(test), "training_breaths": len(train_keys),
        "validation_breaths": n_valid, "holdout_breaths": len(holdout_keys),
        "validation_scored_rows": int(valid.sum()), "training_scored_rows": int(scored.sum()),
        "holdout_scored_rows": int(test.u_out.eq(0).sum()), "validation_mae": scores, "best_iterations": iterations,
        "leaderboard_top_reference": float(pd.read_csv(checkout / board, usecols=["score"]).score.min()),
        "submission_sha256": submission_hash, "official_grade": official, "elapsed_seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "data", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--rounds", type=int, default=180)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    report = replay(args.checkout, args.data, args.output, args.rounds, args.threads)
    if sys.platform == "linux":
        import resource

        report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(report, indent=2, allow_nan=False))
