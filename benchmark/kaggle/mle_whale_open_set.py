"""Score open-set image retrieval on Whale Identification and Dog Breed."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.kaggle.mle_grading import PIN, grade
from studio.image_transfer import encode_images
from studio.open_set_images import fit_open_set, reciprocal_rank


WHALE = "whale-categorization-playground"
DOG = "dog-breed-identification"


def digest(path, method="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, method).hexdigest()


def load_embeddings(cache, name, identifiers):
    path = cache / f"{name}-features.npz"
    with np.load(path, allow_pickle=False) as bundle:
        if not np.array_equal(bundle["identifiers"], identifiers):
            raise ValueError(f"Cached {name} image IDs differ from the published order")
        return bundle["features"], str(bundle["weights"]), str(bundle["device"]), digest(path)


def read_features(public, cache, training, test, *, extension=""):
    if cache:
        train, weights, device, train_hash = load_embeddings(cache, "train", training)
        predict, other_weights, other_device, test_hash = load_embeddings(cache, "test", test)
        hashes = {"train-features.npz": train_hash, "test-features.npz": test_hash}
    else:
        train, weights, device = encode_images((public / "train" / f"{key}{extension}" for key in training),
                                              channels_last=True)
        predict, other_weights, other_device = encode_images((public / "test" / f"{key}{extension}" for key in test),
                                                           channels_last=True)
        hashes = {}
    if weights != other_weights or device != other_device:
        raise ValueError("Training and prediction features must use the same model and device")
    return train, predict, {"encoder": "efficientnet_b0", "weights": weights, "device": device,
                            "embedding_dimensions": train.shape[1], "embedding_sha256": hashes}


def verify_leaderboard(checkout):
    board = Path("mlebench") / "competitions" / WHALE / "leaderboard.csv"
    pointer = subprocess.check_output(["git", "show", f"{PIN}:{board.as_posix()}"], cwd=checkout, text=True)
    expected = next(line.removeprefix("oid sha256:") for line in pointer.splitlines() if line.startswith("oid sha256:"))
    if digest(checkout / board) != expected:
        raise ValueError("Fetch the pinned leaderboard before scoring")
    return float(pd.read_csv(checkout / board, usecols=["score"]).score.max())


def holdout_metrics(targets, predictions, unknown):
    truth = np.asarray(targets)
    is_unknown = truth == unknown
    score = reciprocal_rank(truth, predictions)
    unknown_first = np.array([row[0] == unknown for row in predictions])
    return {
        name: {"images": int(mask.sum()), "map_at_5": float(score[mask].mean()),
               "predicted_unknown_first_rate": float(unknown_first[mask].mean())}
        for name, mask in (("all", np.ones(len(truth), dtype=bool)), ("known", ~is_unknown), ("unknown", is_unknown))
        if mask.any()
    }


def whales(checkout, data, output, cache):
    public = data / WHALE / "prepared" / "public"
    train = pd.read_csv(public / "train.csv", dtype=str, keep_default_na=False)
    sample = pd.read_csv(public / "sample_submission.csv", dtype=str, keep_default_na=False)
    if (not train.Image.is_unique or not sample.Image.is_unique or sample.Image.isin(train.Image).any()
            or (train.Id == "").any()):
        raise ValueError("Expected disjoint image IDs and nonempty training labels")
    training, test, evidence = read_features(public, cache, train.Image.to_numpy(dtype=str),
                                             sample.Image.to_numpy(dtype=str))
    result = fit_open_set(training, train.Id, test, unknown="new_whale")
    predictions = result.pop("predictions")
    if any(len(row) != 5 or len(set(row)) != 5 for row in predictions):
        raise ValueError("Whale scoring requires five distinct identities for every row")
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    sample.assign(Id=[" ".join(row) for row in predictions]).to_csv(submission, index=False)
    official = grade(checkout, data, submission, WHALE)
    baseline = grade(checkout, data, public / "sample_submission.csv", WHALE)
    answers = pd.read_csv(data / WHALE / "prepared" / "private" / "test.csv", dtype=str).set_index(
        "Image", verify_integrity=True
    ).loc[sample.Image, "Id"]
    train_hash = {digest(public / "train" / name) for name in train.Image}
    test_hash = {digest(public / "test" / name) for name in sample.Image}
    return {
        "competition": WHALE, "mle_bench_commit": PIN, "official_grade": official,
        "fixed_sample_prediction_map_at_5": baseline["score"], "leaderboard_top_reference": verify_leaderboard(checkout),
        "submission_sha256": digest(submission), "training_images": len(train), "prediction_images": len(sample),
        "holdout": holdout_metrics(answers, predictions, "new_whale"),
        "identical_image_hashes_across_split": len(train_hash & test_hash), **evidence, **result,
    }


def dogs(data, cache):
    prepared = data / DOG / "prepared"
    public = prepared / "public"
    md5 = {"public/labels.csv": "0ab1a234cd6b80e9efd617e305a4eda5",
           "public/sample_submission.csv": "30c85225fcd6e22dc51a7d94a333575f",
           "private/test.csv": "83d0c48056db066d07102ee13aaecc08"}
    if any(digest(prepared / name, "md5") != expected for name, expected in md5.items()):
        raise ValueError("Dog Breed transfer requires the pinned prepared files")
    train = pd.read_csv(public / "labels.csv", dtype=str)
    sample = pd.read_csv(public / "sample_submission.csv", dtype={"id": str})
    training, test, evidence = read_features(public, cache, train.id.to_numpy(dtype=str),
                                             sample.id.to_numpy(dtype=str), extension=".jpg")
    known = np.unique(train.breed)
    unseen = np.random.default_rng(17).choice(known, round(.20 * len(known)), replace=False)
    gallery_rows = ~train.breed.isin(unseen).to_numpy()
    result = fit_open_set(training[gallery_rows], train.breed.to_numpy()[gallery_rows], test, unknown="unknown_breed")
    predictions = result.pop("predictions")
    truth = pd.read_csv(prepared / "private" / "test.csv", dtype={"id": str}).set_index(
        "id", verify_integrity=True
    ).loc[sample.id]
    values = truth.to_numpy()
    if not np.isin(values, [0, 1]).all() or not (values.sum(axis=1) == 1).all():
        raise ValueError("Expected one valid answer breed per Dog Breed image")
    answers = truth.idxmax(axis=1)
    targets = answers.where(~answers.isin(unseen), "unknown_breed")
    return {
        "dataset": "Dog Breed Identification open-set transfer", "withheld_breeds": sorted(unseen.tolist()),
        "source_training_images": len(train), "prediction_images": len(sample),
        "holdout": holdout_metrics(targets, predictions, "unknown_breed"),
        "input_csv_sha256": {str(path.relative_to(prepared)): digest(path) for path in
                             (public / "labels.csv", public / "sample_submission.csv", prepared / "private" / "test.csv")},
        **evidence, **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="task", required=True)
    whale = modes.add_parser("whale")
    whale.add_argument("checkout", type=Path)
    whale.add_argument("data", type=Path)
    whale.add_argument("output", type=Path)
    whale.add_argument("--embeddings", type=Path)
    dog = modes.add_parser("dog")
    dog.add_argument("data", type=Path)
    dog.add_argument("--embeddings", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    report = (whales(args.checkout.resolve(), args.data.resolve(), args.output.resolve(), args.embeddings)
              if args.task == "whale" else dogs(args.data, args.embeddings))
    print(json.dumps({**report, "elapsed_seconds": time.monotonic() - start}, indent=2, allow_nan=False))
