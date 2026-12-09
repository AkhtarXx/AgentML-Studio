"""Generate and grade the Spooky Author Identification submission offline."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark.kaggle.mle_grading import PIN, grade


TASK = "spooky-author-identification"


def write_submission(sample_path, prediction, output):
    with sample_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("The sample submission has no header")
        identifier, *labels = reader.fieldnames
        sample_ids = [row[identifier] for row in reader]
    classes = prediction["classes"]
    expected = prediction["prediction_ids"]
    probabilities = prediction["probabilities"]
    if len(set(expected)) != len(expected) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Submission IDs must be unique")
    if set(sample_ids) != set(expected) or len(expected) != len(probabilities):
        raise ValueError("Prediction IDs do not match sample submission")
    if len(labels) != len(classes) or set(labels) != set(classes):
        raise ValueError("Prediction classes do not match sample submission")
    positions = [classes.index(label) for label in labels]
    by_id = dict(zip(expected, probabilities, strict=True))
    rows = []
    for key in sample_ids:
        row = by_id[key]
        if len(row) != len(classes) or not all(0 <= value <= 1 for value in row) or not math.isclose(
            sum(row), 1, abs_tol=1e-8
        ):
            raise ValueError("Each prediction row must contain normalized class probabilities")
        rows.append([key, *(row[position] for position in positions)])
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([identifier, *labels])
        writer.writerows(rows)


def run(checkout, data_dir, output):
    public = data_dir / TASK / "prepared" / "public"
    output.mkdir(parents=True, exist_ok=True)
    submission_path = output / "submission.csv"
    with TemporaryDirectory() as directory:
        prediction_path = Path(directory) / "text_predictions.json"
        subprocess.run([
            sys.executable, "-m", "studio.cli", "text-train", "--train", str(public / "train.csv"),
            "--predict", str(public / "test.csv"), "--text-column", "text", "--target", "author",
            "--id", "id", "--output", str(prediction_path),
        ], check=True)
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
    write_submission(public / "sample_submission.csv", prediction, submission_path)
    official = grade(checkout, data_dir, submission_path, TASK)
    with submission_path.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "competition": TASK, "mle_bench_commit": PIN,
        "prediction_rows": len(prediction["prediction_ids"]), "submission_sha256": fingerprint,
        "selected": prediction["selected"], "validation_log_loss": prediction["validation_log_loss"],
        "official_grade": official,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "data_dir", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    print(json.dumps(run(args.checkout, args.data_dir, args.output), indent=2, allow_nan=False))
