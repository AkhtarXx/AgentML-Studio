"""Use the pinned Jigsaw task to grade a sparse multi-label text classifier."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from benchmark.kaggle.mle_grading import PIN, grade
from studio.text_multilabel import classify_multilabel


TASK = "jigsaw-toxic-comment-classification-challenge"
CLASSES = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def replay(checkout, data_dir, output):
    public = data_dir / TASK / "prepared" / "public"
    train, test = (pd.read_csv(public / path, dtype={"id": str}) for path in ("train.csv", "test.csv"))
    if (not train.id.is_unique or not test.id.is_unique or test.id.isin(train.id).any()
            or train.id.isna().any() or test.id.isna().any()):
        raise ValueError("Training and test comment IDs must be present, unique and disjoint")
    estimator = classify_multilabel(train.comment_text.fillna(""), train[CLASSES], test.comment_text.fillna(""))
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    probabilities = estimator.pop("probabilities")
    pd.DataFrame(probabilities, columns=CLASSES).assign(id=test.id)[["id", *CLASSES]].to_csv(submission, index=False)
    official = grade(checkout, data_dir, submission, TASK)
    truth = pd.read_csv(public.parent / "private" / "test.csv", dtype={"id": str}).set_index("id")
    truth = truth.loc[test.id, CLASSES]
    # Some Kaggle public-test rows are present with unavailable labels.
    per_label = {}
    for i, label in enumerate(CLASSES):
        known = truth[label].isin([0, 1]).to_numpy()
        per_label[label] = float(roc_auc_score(truth[label].to_numpy()[known], probabilities[known, i]))
    return {
        "competition": TASK, "mle_bench_commit": PIN, "training_rows": len(train), "prediction_rows": len(test),
        "scored_rows": int((truth.sum(axis=1) >= 0).sum()),
        "labels": CLASSES, "holdout_auc_by_label": per_label, "official_grade": official,
        "submission_sha256": hashlib.sha256(submission.read_bytes()).hexdigest(), **estimator,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("checkout", "data_dir", "output"):
        parser.add_argument(field, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    start = time.monotonic()
    result = replay(args.checkout, args.data_dir, args.output)
    if sys.platform == "linux":
        import resource

        result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({**result, "elapsed_seconds": time.monotonic() - start}, indent=2, allow_nan=False))
