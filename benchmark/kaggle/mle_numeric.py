"""Run a numeric multiclass submission against the pinned Leaf Classification task."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from benchmark.kaggle.mle_grading import PIN, grade
from benchmark.kaggle.mle_text import write_submission
from studio.multiclass import classify_numeric


TASK = "leaf-classification"


def replay(checkout, data_dir, output):
    public = data_dir / TASK / "prepared" / "public"
    train = pd.read_csv(public / "train.csv", dtype={"id": str})
    test = pd.read_csv(public / "test.csv", dtype={"id": str})
    columns = test.columns.drop("id").tolist()
    if train.columns.drop(["id", "species"]).tolist() != columns or len(columns) != 192:
        raise ValueError("Expected the same 192 leaf descriptors in training and prediction")
    if set(train["id"]) & set(test["id"]):
        raise ValueError("Leaf identifiers overlap across the prepared split")
    prediction = classify_numeric(train[columns], train["species"], test[columns])
    prediction["prediction_ids"] = test["id"].tolist()
    output.mkdir(parents=True, exist_ok=True)
    file = output / "submission.csv"
    write_submission(public / "sample_submission.csv", prediction, file)
    with file.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "competition": TASK, "mle_bench_commit": PIN, "training_rows": len(train),
        "prediction_rows": len(test), "features": len(columns), "classes": len(prediction["classes"]),
        "selected": prediction["selected"], "validation_log_loss": prediction["validation_log_loss"],
        "submission_sha256": checksum, "official_grade": grade(checkout, data_dir, file, TASK),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "data_dir", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    print(json.dumps(replay(args.checkout, args.data_dir, args.output), indent=2, allow_nan=False))
