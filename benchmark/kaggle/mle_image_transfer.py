"""Score a frozen image encoder on Dog Breed and Oxford Flowers 102."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.kaggle.mle_grading import PIN, grade
from studio.image_transfer import classify_embeddings, encode_images


TASK = "dog-breed-identification"


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_fingerprints(directory, identifiers):
    hashes = [fingerprint(directory / f"{key}.jpg") for key in identifiers]
    aggregate = hashlib.sha256("".join(hashes).encode()).hexdigest()
    return aggregate, set(hashes)


def dogs(checkout, data, output, embeddings):
    public = data / TASK / "prepared" / "public"
    train = pd.read_csv(public / "labels.csv", dtype={"id": str})
    sample = pd.read_csv(public / "sample_submission.csv", dtype={"id": str})
    if (train.id.isna().any() or sample.id.isna().any() or not train.id.is_unique
            or not sample.id.is_unique or sample.id.isin(train.id).any()):
        raise ValueError("Expected unique and disjoint image identifiers")
    train_fingerprint, train_hashes = image_fingerprints(public / "train", train.id)
    test_fingerprint, test_hashes = image_fingerprints(public / "test", sample.id)
    if embeddings:
        arrays = []
        for name, identifiers in (("train", train.id), ("test", sample.id)):
            with np.load(embeddings / f"{name}-features.npz", allow_pickle=False) as bundle:
                if not np.array_equal(bundle["identifiers"], identifiers):
                    raise ValueError(f"Cached {name} image IDs differ from input order")
                arrays.append((bundle["features"], str(bundle["weights"]), str(bundle["device"])))
        (training, weights, device), (prediction, test_weights, test_device) = arrays
        input_hashes = {name: fingerprint(embeddings / name)
                        for name in ("train-features.npz", "test-features.npz")}
    else:
        training, weights, device = encode_images(public / "train" / f"{key}.jpg" for key in train.id)
        prediction, test_weights, test_device = encode_images(public / "test" / f"{key}.jpg" for key in sample.id)
        input_hashes = {}
    if weights != test_weights or device != test_device:
        raise ValueError("Training and prediction must use the same encoder and device")
    report = classify_embeddings(training, train.breed, prediction)
    if set(report["classes"]) != set(sample.columns) - {"id"}:
        raise ValueError("Prediction classes differ from the pinned submission schema")
    probabilities = pd.DataFrame(report.pop("probabilities"), columns=report["classes"])
    submission = output / "submission.csv"
    output.mkdir(exist_ok=True, parents=True)
    probabilities.assign(id=sample.id)[sample.columns].to_csv(submission, index=False)
    official = grade(checkout, data, submission, TASK)
    return {
        "competition": TASK, "mle_bench_commit": PIN, "training_images": len(train),
        "prediction_images": len(sample), "embedding_dimensions": training.shape[1],
        "encoder": "efficientnet_b0", "weights": weights, "device": device, "input_embedding_sha256": input_hashes,
        "input_image_sha256": {"train": train_fingerprint, "test": test_fingerprint},
        "duplicate_image_hashes_across_split": len(train_hashes & test_hashes),
        "submission_sha256": fingerprint(submission), "official_grade": official, **report,
    }


def flowers(root):
    import tarfile

    from scipy.io import loadmat
    from sklearn.metrics import accuracy_score, log_loss

    splits = loadmat(root / "setid.mat", squeeze_me=True)
    labels = loadmat(root / "imagelabels.mat", squeeze_me=True)["labels"]
    fit, valid, test = (splits[key] for key in ("trnid", "valid", "tstid"))
    if not np.array_equal(np.sort(np.concatenate((fit, valid, test))), np.arange(1, len(labels) + 1)):
        raise ValueError("Published Flowers splits must partition every image exactly once")
    source = root / "102flowers.tgz"
    images = root / "jpg"
    if not images.is_dir():
        with tarfile.open(source, "r:gz") as archive:
            archive.extractall(root, filter="data")
    training_ids = np.concatenate((fit, valid))
    training, weights, device = encode_images(images / f"image_{key:05d}.jpg" for key in training_ids)
    test_features, test_weights, test_device = encode_images(images / f"image_{key:05d}.jpg" for key in test)
    if weights != test_weights or device != test_device:
        raise ValueError("Training and prediction must use the same encoder and device")
    report = classify_embeddings(training, labels[training_ids - 1], test_features)
    probabilities = report.pop("probabilities")
    targets = labels[test - 1]
    predicted = np.asarray(report["classes"])[probabilities.argmax(axis=1)]
    return {
        "dataset": "Oxford Flowers 102", "training_images": len(training_ids),
        "prediction_images": len(test), "embedding_dimensions": training.shape[1],
        "encoder": "efficientnet_b0", "weights": weights, "device": device,
        "input_sha256": {name: fingerprint(root / name) for name in ("102flowers.tgz", "imagelabels.mat", "setid.mat")},
        "holdout_accuracy": float(accuracy_score(targets, predicted)),
        "holdout_log_loss": float(log_loss(targets, probabilities, labels=report["classes"])), **report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    dog = subparsers.add_parser("dogs")
    for name in ("checkout", "data", "output"):
        dog.add_argument(name, type=lambda value: Path(value).resolve())
    dog.add_argument("--embeddings", type=lambda value: Path(value).resolve())
    subparsers.add_parser("flowers").add_argument("root", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    start = time.monotonic()
    result = dogs(args.checkout, args.data, args.output, args.embeddings) if args.mode == "dogs" else flowers(args.root)
    print(json.dumps({**result, "elapsed_seconds": time.monotonic() - start}, indent=2, allow_nan=False))
