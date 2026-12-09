"""Restore the May 2022 split from DSBench and replay mixed-table classification."""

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
from studio.large_tabular import classify_large


TASK = "tabular-playground-series-may-2022"
CHECKSUMS = {
    "private/gold_submission.csv": "fd2e8a542de49e4f4b46ea1a174db71a",
    "public/sample_submission.csv": "353457517aa847e701141e00a7a774eb",
    "private/test.csv": "0ad7146d50d6a3043b98e9471835db59",
    "public/test.csv": "a15b39583b2c38e02f986251d0292851",
    "public/train.csv": "40ef2671fc5bde862789ff7cfcc48c20",
}


def digest(path, algorithm="md5"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def prepare(source, data_dir):
    from sklearn.model_selection import train_test_split

    def read(name):
        return pd.read_csv(source / name, float_precision="round_trip")

    holdout = read("test.csv").merge(read("test_answer.csv"), on="id", validate="one_to_one")
    original = pd.concat([read("train.csv"), holdout], ignore_index=True).sort_values("id")
    if not np.array_equal(original.id.to_numpy(), np.arange(900_000)):
        raise ValueError("DSBench rows must cover the 900,000 original record identifiers exactly")
    train, test = train_test_split(original, test_size=100_000, random_state=0)
    train.id = np.arange(len(train))
    test.id = np.arange(len(train), len(original))
    labels = test[["id", "target"]]
    base = data_dir / TASK / "prepared"
    for name, table in (
        ("private/gold_submission.csv", labels), ("public/sample_submission.csv", labels.assign(target=.5)),
        ("private/test.csv", test), ("public/test.csv", test.drop(columns="target")), ("public/train.csv", train),
    ):
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)


def reference_grade(checkout, data_dir, submission):
    # The reconstructed feature files may differ from the pinned CSV bytes.
    # This path requires the exact answer and sample hashes before using the pinned scorer.
    script = """
import json, sys
from pathlib import Path
from mlebench.grade import grade_csv
from mlebench.registry import Registry
task, root, submission = sys.argv[1:]
report = grade_csv(Path(submission), Registry(Path(root)).get_competition(task)).to_dict()
report.pop('submission_path', None)
print(json.dumps(report))
"""
    process = subprocess.run([sys.executable, "-c", script, TASK, str(data_dir), str(submission)],
                             cwd=checkout, capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(f"Pinned ROC AUC grader failed: {process.stderr.strip()}")
    return json.loads(process.stdout)


def replay(checkout, data_dir, output, rounds, threads, neural_epochs=0, trees=True):
    base = data_dir / TASK / "prepared"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if revision != PIN:
        raise ValueError(f"Expected MLE-bench checkout at {PIN}")
    leaderboard = Path("mlebench") / "competitions" / TASK / "leaderboard.csv"
    pointer = subprocess.check_output(["git", "show", f"HEAD:{leaderboard.as_posix()}"], cwd=checkout, text=True)
    expected = next(line.removeprefix("oid sha256:") for line in pointer.splitlines() if line.startswith("oid sha256:"))
    if digest(checkout / leaderboard, "sha256") != expected:
        raise ValueError("Fetch the pinned leaderboard Git LFS object before grading")
    actual = {name: digest(base / name) for name in CHECKSUMS}
    for name in ("private/gold_submission.csv", "public/sample_submission.csv"):
        if actual[name] != CHECKSUMS[name]:
            raise ValueError(f"Prepared holdout {name} failed checksum verification")
    train = pd.read_csv(base / "public/train.csv")
    prediction = pd.read_csv(base / "public/test.csv")
    if len(train) != 800_000 or len(prediction) != 100_000:
        raise ValueError("Expected 800,000 training and 100,000 holdout rows")
    if not np.array_equal(prediction.id, np.arange(len(train), len(train) + len(prediction))):
        raise ValueError("Prediction rows do not align with the official sample")
    y, ids = train.pop("target"), prediction.pop("id")
    train.pop("id")
    start = time.monotonic()
    model = classify_large(train, y, prediction, rounds=rounds, threads=threads,
                           neural_epochs=neural_epochs, trees=trees)
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    pd.DataFrame({"id": ids, "target": model.pop("probabilities")}).to_csv(submission, index=False)
    strict = actual == CHECKSUMS
    if strict:
        result = grade(checkout, data_dir, submission, TASK)
    else:
        result = reference_grade(checkout, data_dir, submission)
    if not result["valid_submission"] or not np.isfinite(result["score"]):
        raise ValueError("MLE-bench did not return a valid ROC AUC")
    return {
        "competition": TASK, "mle_bench_commit": PIN, "training_rows": len(train), "holdout_rows": len(prediction),
        "features": train.shape[1], "feature_values": (len(train) + len(prediction)) * train.shape[1],
        "all_prepared_checksums_match": strict, "prepared_md5": actual,
        "submission_sha256": digest(submission, "sha256"),
        "leaderboard_top_reference": float(pd.read_csv(checkout / leaderboard, usecols=["score"])["score"].max()),
        "official_grade" if strict else "reference_grade": result, **model,
        "elapsed_seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "data_dir", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--source", type=Path, help="DSBench CSVs to rebuild the prepared partitions")
    parser.add_argument("--rounds", type=int, default=600)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--neural-epochs", type=int, default=0)
    parser.add_argument("--neural-only", action="store_true")
    args = parser.parse_args()
    if args.source:
        prepare(args.source, args.data_dir)
    result = replay(args.checkout, args.data_dir, args.output, args.rounds, args.threads,
                    args.neural_epochs, not args.neural_only)
    if sys.platform == "linux":
        import resource

        result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result, indent=2, allow_nan=False))
