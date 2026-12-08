"""Run the compact multiclass path on December 2021 and independent UCI Covertype."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split

from benchmark.kaggle.mle_grading import PIN, grade
from studio.multiclass_histogram import classify_histogram, load_numeric_csv


TASK = "tabular-playground-series-dec-2021"
TARGET = "Cover_Type"


def progress(state):
    if (state.iteration + 1) % 20 == 0:
        print(f"Round {state.iteration + 1}: {state.evaluation_result_list}", file=sys.stderr, flush=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cover_features(frame):
    """Represent the two published indicator groups and hydrology distances."""
    def onehot_summary(columns):
        values = frame[:, columns]
        present = values == 1
        count = present.sum(axis=1)
        first = np.where(count, present.argmax(axis=1) + 1, 0)
        return count, first

    area_count, area_first = onehot_summary(slice(10, 14))
    soil_count, soil_first = onehot_summary(slice(14, 54))
    return np.column_stack((frame, np.hypot(frame[:, 3], frame[:, 4]),
                            area_count.astype(np.float32), area_first.astype(np.float32),
                            soil_count.astype(np.float32), soil_first.astype(np.float32)))


def class_metrics(labels, predictions):
    support = {}
    for label in np.unique(labels):
        rows = labels == label
        support[str(label)] = {"rows": int(rows.sum()), "recall": float(np.mean(predictions[rows] == label))}
    return {
        "holdout_balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "holdout_by_class": support,
    }


def mle_run(checkout, data_dir, output, rounds, threads):
    public = data_dir / TASK / "prepared" / "public"
    header = pd.read_csv(public / "train.csv", nrows=0)
    features = [name for name in header if name not in {"Id", TARGET}]
    train, ids, labels = load_numeric_csv(public / "train.csv", features, "Id", TARGET,
                                         id_dtype="int32", target_dtype="int32")
    test, test_ids, _ = load_numeric_csv(public / "test.csv", features, "Id", id_dtype="int32")
    if (train.shape != (3_600_000, 54) or test.shape != (400_000, 54)
            or np.intersect1d(ids, test_ids, assume_unique=True).size):
        raise ValueError("Expected the pinned disjoint train and test shapes")
    print(f"Fit input shape {train.shape}, holdout shape {test.shape}", file=sys.stderr, flush=True)
    model = classify_histogram(cover_features(train), labels, cover_features(test),
                               rounds=rounds, threads=threads, on_progress=progress)
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    estimates = model.pop("predictions")
    pd.DataFrame({"Id": test_ids, TARGET: estimates}).to_csv(submission, index=False)
    official = grade(checkout, data_dir, submission, TASK)
    targets = pd.read_csv(public.parent / "private" / "test.csv", usecols=["Id", TARGET]).set_index("Id")
    diagnostics = class_metrics(targets.loc[test_ids, TARGET].to_numpy(), estimates)
    return {
        "competition": TASK, "mle_bench_commit": PIN,
        "training_rows": len(train), "prediction_rows": len(test),
        "original_feature_values": (len(train) + len(test)) * len(features),
        "original_features": len(features), "engineered_features": 5,
        "submission_sha256": digest(submission), "official_grade": official, **diagnostics, **model,
    }


def uci_run(source, rounds, threads):
    source_table = pd.read_csv(source, header=None, dtype=np.int32, compression="gzip")
    if source_table.shape != (581_012, 55):
        raise ValueError("Expected the published UCI Covertype rows and feature count")
    labels = source_table.pop(54).to_numpy()
    train, test = train_test_split(np.arange(len(labels)), test_size=.20, stratify=labels, random_state=42)
    matrix = source_table.to_numpy(dtype=np.float32)
    report = classify_histogram(cover_features(matrix[train]), labels[train], cover_features(matrix[test]),
                                rounds=rounds, threads=threads, on_progress=progress)
    estimates = report.pop("predictions")
    return {
        "dataset": "UCI Covertype", "training_rows": len(train), "prediction_rows": len(test),
        "original_features": 54, "engineered_features": 5, "input_sha256": digest(source),
        "holdout_accuracy": accuracy_score(labels[test], estimates),
        **class_metrics(labels[test], estimates), **report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode, fields in (("mle", ("checkout", "data_dir", "output")), ("uci", ("dataset",))):
        command = commands.add_parser(mode)
        for field in fields:
            command.add_argument(field, type=lambda value: Path(value).resolve())
        command.add_argument("--rounds", type=int, default=180)
        command.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    start = time.monotonic()
    if args.mode == "mle":
        result = mle_run(args.checkout, args.data_dir, args.output, args.rounds, args.threads)
    else:
        result = uci_run(args.dataset, args.rounds, args.threads)
    if sys.platform == "linux":
        import resource

        result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["elapsed_seconds"] = time.monotonic() - start
    print(json.dumps(result, indent=2, allow_nan=False))
