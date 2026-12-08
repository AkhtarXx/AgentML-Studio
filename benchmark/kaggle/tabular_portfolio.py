"""Evaluate Studio model selection on public mixed, wide and large tabular data."""

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import lightgbm
import numpy as np

from libs.harness_core.training_split import build_split_manifest
from studio.trainer import TrainingConfig, train_baseline, verify_training_run


def ames(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    features = [name for name in reader.fieldnames if name not in {"Id", "SalePrice"}]
    return rows, features, "SalePrice", {}


def read_array(archive, suffix, **options):
    member, = [name for name in archive.namelist() if name.endswith(suffix)]
    with archive.open(member) as stream:
        return np.loadtxt(stream, **options)


def event_rows(data, labels, features, **extra):
    return [
        dict(zip(features, values.tolist()), outcome=str(label), **extra)
        for values, label in zip(data, labels, strict=True)
    ]


def miniboone(path):
    with ZipFile(path) as archive:
        member, = [name for name in archive.namelist() if name.endswith("MiniBooNE_PID.txt")]
        with archive.open(member) as stream:
            signal, background = map(int, stream.readline().split())
            events = np.loadtxt(stream, dtype=np.float32)
    if events.shape != (signal + background, 50):
        raise ValueError("MiniBooNE observations disagree with the event header")
    features = [f"particle_variable_{i:02d}" for i in range(events.shape[1])]
    labels = np.arange(len(events)) < signal
    return event_rows(events, labels, features), features, "outcome", {}


def arcene(path):
    with ZipFile(path) as archive:
        train = read_array(archive, "arcene_train.data", dtype=np.int32)
        train_labels = read_array(archive, "arcene_train.labels", dtype=np.int32)
        valid = read_array(archive, "arcene_valid.data", dtype=np.int32)
        valid_labels = read_array(archive, "arcene_valid.labels", dtype=np.int32)
    if train.shape != (100, 10000) or valid.shape != train.shape:
        raise ValueError("ARCENE requires both published 100-row labeled partitions")
    features = [f"spectrum_{i:05d}" for i in range(train.shape[1])]
    # Partition markers encode the published split and are excluded from predictors.
    rows = event_rows(train, train_labels, features, boundary="2000-01-01")
    rows.extend(event_rows(valid, valid_labels, features, boundary="2000-01-02"))
    return rows, features, "outcome", {"time_column": "boundary", "cutoff": "2000-01-02"}


def run_case(loader, task, path):
    started = time.monotonic()
    rows, features, target, split = loader(path)
    options = dict(seed=42, **split)
    # A split marker with one timestamp per partition would prevent a temporal
    # inner split. Use ordered source positions within each published partition.
    if split:
        from datetime import datetime, timedelta

        boundary = datetime.fromisoformat(split["cutoff"])
        for index, row in enumerate(rows):
            row["boundary"] = (boundary + timedelta(seconds=index - len(rows) // 2)).isoformat()
    manifest = build_split_manifest(loader.__name__, 1, rows, target=target, **options)
    config = TrainingConfig(task=task, features=features, budget_seconds=900,
                            boosting=True, sentinels=["NA"] if loader is ames else [])
    result = train_baseline(rows, manifest, config)
    verify_training_run(rows, manifest, result)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "rows": len(rows), "features": len(features), "feature_values": len(rows) * len(features),
        "test_rows": result["test"]["support"], "input_sha256": digest, "manifest_hash": manifest.manifest_hash,
        "metric": result["selection_metric"], "candidates": result["validation"],
        "selected": result["selected"], "holdout": result["test"]["scores"],
        "train_seconds": result["seconds"], "verified": True, "elapsed_seconds": time.monotonic() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--case", choices=["ames", "miniboone", "arcene"], required=True)
    args = parser.parse_args()
    loader, task, filename = {
        "ames": (ames, "regression", "ames.csv"),
        "arcene": (arcene, "classification", "arcene.zip"),
        "miniboone": (miniboone, "classification", "miniboone.zip"),
    }[args.case]
    print(f"Evaluating {args.case}", file=sys.stderr, flush=True)
    print(json.dumps({
        "dataset": args.case, "python": platform.python_version(), "numpy": np.__version__,
        "lightgbm": lightgbm.__version__, "result": run_case(loader, task, args.inputs / filename),
    }, indent=2, allow_nan=False))
