"""Restore grayscale document pages and grade the pinned MLE-bench replay."""

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pyarrow.parquet import ParquetFile
from sklearn.model_selection import train_test_split

from benchmark.kaggle.mle_grading import PIN, grade
from studio.restoration import pixel_rmse, restore_documents


TASK = "denoising-dirty-documents"


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def load_pages(path):
    pages = {}
    for batch in ParquetFile(path).iter_batches(batch_size=16, columns=["image"]):
        for row in batch.to_pylist():
            item = row["image"]
            name = Path(item["path"]).name
            if not name.endswith(".png") or name in pages:
                raise ValueError(f"Invalid or duplicate document ID: {name}")
            with Image.open(io.BytesIO(item["bytes"])) as image:
                pages[name] = np.array(image.convert("L"))
    return pages


def write_pixels(path, documents):
    with path.open("w", encoding="utf-8", newline="") as stream:
        for index, (name, values) in enumerate(documents):
            stem = Path(name).stem
            height, width = values.shape
            ids = [f"{stem}_{row}_{col}" for row in range(1, height + 1) for col in range(1, width + 1)]
            pd.DataFrame({"id": ids, "value": values.ravel()}).to_csv(stream, index=False, header=index == 0)


def replay(noisy_path, cleaned_path, checkout, data_dir, output, epochs):
    noisy, cleaned = load_pages(noisy_path), load_pages(cleaned_path)
    if len(noisy) != 144 or set(noisy) != set(cleaned) or any(noisy[n].shape != cleaned[n].shape for n in noisy):
        raise ValueError("Expected the 144 published matching document pairs")
    train, test = train_test_split(sorted(noisy), test_size=.2, random_state=0)
    test.sort()
    public = data_dir / TASK / "prepared" / "public"
    private = data_dir / TASK / "prepared" / "private"
    for folder in (public, private, output):
        folder.mkdir(parents=True, exist_ok=True)
    sample, answers = public / "sampleSubmission.csv", private / "answers.csv"
    write_pixels(sample, ((page, np.ones(noisy[page].shape, dtype=np.int8)) for page in test))
    if digest(sample, "md5") != "b9ae2607ee98bd6b9903de500a53bf90":
        raise ValueError("Sample pixels do not match the pinned task")
    print("Prepared holdout pixel IDs verified", flush=True, file=sys.stderr)
    estimate = restore_documents(
        (noisy[page] for page in train), (cleaned[page] for page in train),
        (noisy[page] for page in test), epochs=epochs,
    )
    submission = output / "submission.csv"
    restored = estimate.pop("pages")
    write_pixels(submission, zip(test, restored, strict=True))
    write_pixels(answers, ((page, cleaned[page].astype(np.float64) / 255) for page in test))
    if digest(answers, "md5") != "5701cc4b5e1d59aedbb6aea4434d093a":
        raise ValueError("Prepared image targets differ from the pinned task")
    identity = pixel_rmse((cleaned[page] for page in test),
                          (noisy[page].astype(np.float32) / 255 for page in test))
    return {
        "competition": TASK, "mle_bench_commit": PIN, "training_pages": len(train), "prediction_pages": len(test),
        "holdout_pixels": sum(noisy[page].size for page in test), "holdout_identity_rmse": identity,
        "input_sha256": {p.name: digest(p) for p in (noisy_path, cleaned_path)},
        "submission_sha256": digest(submission), "official_grade": grade(checkout, data_dir, submission, TASK),
        **estimate,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("noisy", "clean", "checkout", "data_dir", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    start = time.monotonic()
    result = replay(args.noisy, args.clean, args.checkout, args.data_dir, args.output, args.epochs)
    print(json.dumps({**result, "elapsed_seconds": time.monotonic() - start}, indent=2, allow_nan=False))
