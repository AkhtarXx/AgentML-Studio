"""Replay three public NIPS 2003 feature-selection datasets on their released labels."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import sklearn
from scipy.sparse import csr_matrix, issparse
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

from studio.wide import classify_wide


SHAPES = {"arcene": (100, 100, 10_000), "dexter": (300, 300, 20_000), "gisette": (6000, 1000, 5000)}


def member(archive, filename):
    path, = (name for name in archive.namelist() if Path(name).name == filename)
    return archive.open(path)


def read_features(archive, name, partition, width):
    with member(archive, f"{name}_{partition}.data") as stream:
        if name != "dexter":
            return np.loadtxt(stream, dtype=np.float32)
        values, indices, pointers = [], [], [0]
        for line in stream:
            for token in line.split():
                index, value = token.split(b":")
                indices.append(int(index) - 1)
                values.append(float(value))
            pointers.append(len(values))
        matrix = csr_matrix((np.asarray(values, dtype=np.float32), indices, pointers),
                            shape=(len(pointers) - 1, width))
        matrix.check_format(full_check=True)
        return matrix


def metrics(truth, predicted):
    return {
        "brier": brier_score_loss(truth, predicted),
        "balanced_accuracy": balanced_accuracy_score(truth, predicted >= .5),
        "roc_auc": roc_auc_score(truth, predicted),
    }


def replay(dataset, path):
    start = time.monotonic()
    n_train, n_valid, width = SHAPES[dataset]
    with ZipFile(path) as archive:
        train = read_features(archive, dataset, "train", width)
        holdout = read_features(archive, dataset, "valid", width)
        with member(archive, f"{dataset}_train.labels") as stream:
            labels = np.loadtxt(stream, dtype=np.int8)
        if train.shape != (n_train, width) or holdout.shape != (n_valid, width) or set(labels) != {-1, 1}:
            raise ValueError("Input does not match the published partition dimensions and labels")
        model = classify_wide(train, labels, holdout)
        with member(archive, f"{dataset}_valid.labels") as stream:
            truth = np.loadtxt(stream, dtype=np.int8) == 1
    reference = np.full(n_valid, np.mean(labels == 1))
    holdout_result = metrics(truth, model.pop("probabilities"))
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "dataset": dataset, "training_rows": n_train, "holdout_rows": n_valid,
        "feature_values": (n_train + n_valid) * width,
        "stored_nonzero_values": int(train.nnz + holdout.nnz) if issparse(train) else None,
        "input_sha256": digest, **model, "holdout": holdout_result, "holdout_prior": metrics(truth, reference),
        "python": platform.python_version(), "sklearn": sklearn.__version__, "elapsed_seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SHAPES)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.dataset, args.archive), indent=2, allow_nan=False))
