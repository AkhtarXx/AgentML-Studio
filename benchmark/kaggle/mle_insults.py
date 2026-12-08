"""Grade binary text classification using the pinned Detecting Insults task."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from benchmark.kaggle.mle_grading import PIN, grade
from studio.text import classify_text


TASK = "detecting-insults-in-social-commentary"
SOURCE_PIN = "2bfbf40c45d90bfe05f50e872526a2964608a132"


def run(checkout, data_dir, output):
    folder = data_dir / TASK / "prepared" / "public"
    train, test, sample = (pd.read_csv(folder / name) for name in (
        "train.csv", "test.csv", "sample_submission_null.csv",
    ))
    if not test.Comment.equals(sample.Comment) or not test.Date.equals(sample.Date):
        raise ValueError("Test records and sample submission must have identical text and date order")
    model = classify_text(train.Comment, train.Insult.astype(str), test.Comment, metric="roc_auc")
    if model["classes"] != ["0", "1"]:
        raise ValueError("Expected the original binary classes")
    sample["Insult"] = model.pop("probabilities")[:, 1]
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    sample.to_csv(submission, index=False)
    return {
        "competition": TASK, "mle_bench_commit": PIN, "source_commit": SOURCE_PIN,
        "training_rows": len(train), "prediction_rows": len(test),
        "submission_sha256": hashlib.sha256(submission.read_bytes()).hexdigest(),
        "official_grade": grade(checkout, data_dir, submission, TASK), **model,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkout", "data_dir", "output"):
        parser.add_argument(arg, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    print(json.dumps(run(args.checkout, args.data_dir, args.output), indent=2, allow_nan=False))
