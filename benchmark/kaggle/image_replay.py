"""Run image classification on MLE-bench Aerial Cactus and published CIFAR-10."""

import argparse
import csv
import hashlib
import io
import json
import platform
import tarfile
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, log_loss

from benchmark.kaggle.mle_grading import PIN, grade
from studio.image import classify_images, load_rgb_zip


CACTUS = "aerial-cactus-identification"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay_cactus(checkout, data_dir, output, epochs):
    public = data_dir / CACTUS / "prepared" / "public"
    train = read_csv(public / "train.csv")
    sample = read_csv(public / "sample_submission.csv")
    fit_ids = [row["id"] for row in train]
    test_ids = [row["id"] for row in sample]
    if set(fit_ids) & set(test_ids):
        raise ValueError("Cactus training and test identifiers overlap")
    training = load_rgb_zip(public / "train.zip", fit_ids)
    prediction = load_rgb_zip(public / "test.zip", test_ids)
    labels = [int(row["has_cactus"]) for row in train]
    result = classify_images(training, labels, prediction, metric="roc_auc", epochs=epochs, flip=True)
    probabilities = result.pop("probabilities")[:, result["classes"].index(1)]
    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid image probabilities")
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    with submission.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "has_cactus"])
        writer.writerows(zip(test_ids, probabilities, strict=True))
    official = grade(checkout, data_dir, submission, CACTUS)
    return {
        "competition": CACTUS, "mle_bench_commit": PIN,
        "training_images": len(training), "prediction_images": len(prediction),
        "input_image_sha256": {name: file_digest(public / name) for name in ("train.zip", "test.zip")},
        "submission_sha256": file_digest(submission), "official_grade": official, **result,
    }


def read_cifar_batch(archive, name):
    member = archive.getmember(f"cifar-10-batches-bin/{name}.bin")
    with archive.extractfile(member) as stream:
        examples = np.frombuffer(stream.read(), dtype=np.uint8).reshape(10_000, 3073)
    return examples[:, 1:].reshape(-1, 3, 32, 32).copy(), examples[:, 0].copy()


def read_cifar_parquet(path, expected_rows):
    from PIL import Image
    from pyarrow.parquet import ParquetFile

    parquet = ParquetFile(path)
    if parquet.metadata.num_rows != expected_rows:
        raise ValueError("Unexpected row count in CIFAR-10 parquet")
    images = np.empty((expected_rows, 3, 32, 32), dtype=np.uint8)
    labels = np.empty(expected_rows, dtype=np.int64)
    index = 0
    for batch in parquet.iter_batches(batch_size=512, columns=["img", "label"]):
        for row in batch.to_pylist():
            with Image.open(io.BytesIO(row["img"]["bytes"])) as image:
                images[index] = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
            labels[index] = row["label"]
            index += 1
    return images, labels


def replay_cifar(path, epochs, test_parquet=None):
    if test_parquet:
        images, labels = read_cifar_parquet(path, 50_000)
        test, test_labels = read_cifar_parquet(test_parquet, 10_000)
        fingerprints = {"train_parquet": file_digest(path), "test_parquet": file_digest(test_parquet)}
    else:
        with tarfile.open(path, "r:gz") as archive:
            batches = [read_cifar_batch(archive, f"data_batch_{index}") for index in range(1, 6)]
            test, test_labels = read_cifar_batch(archive, "test_batch")
        images, labels = (np.concatenate(parts) for parts in zip(*batches, strict=True))
        fingerprints = {"binary_archive": file_digest(path)}
    result = classify_images(images, labels, test, epochs=epochs, flip=True)
    probabilities = result.pop("probabilities")
    return {
        "dataset": "CIFAR-10", "training_images": len(images), "prediction_images": len(test),
        "input_sha256": fingerprints,
        "holdout_accuracy": accuracy_score(test_labels, np.array(result["classes"])[probabilities.argmax(axis=1)]),
        "holdout_log_loss": log_loss(test_labels, probabilities, labels=result["classes"]), **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    cactus = tasks.add_parser("cactus")
    for field in ("checkout", "data_dir", "output"):
        cactus.add_argument(field, type=lambda value: Path(value).resolve())
    cifar = tasks.add_parser("cifar")
    cifar.add_argument("archive", type=Path)
    cifar.add_argument("--test-parquet", type=Path)
    for task in (cactus, cifar):
        task.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    start = time.monotonic()
    if args.task == "cactus":
        result = replay_cactus(args.checkout, args.data_dir, args.output, args.epochs)
    else:
        result = replay_cifar(args.archive, args.epochs, args.test_parquet)
    print(json.dumps({
        **result, "epochs_tested": args.epochs, "python": platform.python_version(),
        "elapsed_seconds": time.monotonic() - start,
    }, indent=2, allow_nan=False))
