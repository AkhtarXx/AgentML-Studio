"""Replay a DSBench binary competition using Studio's mixed-table learner."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from studio.large_tabular import classify_large


def run(root, target, rounds, threads, neural_epochs=0, trees=True):
    start = time.monotonic()
    paths = [root / name for name in ("train.csv", "test.csv", "test_answer.csv")]
    train, test = (pd.read_csv(path) for path in paths[:2])
    for table in (train, test):
        if table.id.isna().any() or not table.id.is_unique:
            raise ValueError("Expected nonmissing unique row IDs")
    labels, ids = train.pop(target), test.pop("id")
    if ids.isin(train.pop("id")).any():
        raise ValueError("Training and holdout row IDs overlap")
    estimate = classify_large(train, labels, test, rounds=rounds, threads=threads,
                              neural_epochs=neural_epochs, trees=trees)
    predictions = estimate.pop("probabilities")
    answers = pd.read_csv(paths[2]).set_index("id", verify_integrity=True)[target]
    if len(answers) != len(ids) or not ids.isin(answers.index).all():
        raise ValueError("Answers must cover exactly the prediction rows")
    y = answers.loc[ids].to_numpy() == estimate["classes"][1]
    fingerprints = {}
    for path in paths:
        with path.open("rb") as stream:
            fingerprints[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "training_rows": len(train), "holdout_rows": len(test), "features": train.shape[1],
        "feature_values": (len(train) + len(test)) * train.shape[1],
        "holdout_roc_auc": float(roc_auc_score(y, predictions)),
        "holdout_average_precision": float(average_precision_score(y, predictions)),
        "holdout_positive_rate": float(np.mean(y)), "input_sha256": fingerprints,
        "elapsed_seconds": time.monotonic() - start, **estimate,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("target")
    parser.add_argument("--rounds", type=int, default=400)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--neural-epochs", type=int, default=0)
    parser.add_argument("--neural-only", action="store_true")
    args = parser.parse_args()
    result = run(args.inputs, args.target, args.rounds, args.threads, args.neural_epochs, not args.neural_only)
    print(json.dumps(result, indent=2, allow_nan=False))
