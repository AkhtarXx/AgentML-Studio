"""Evaluate frozen YAMNet embeddings on the same published ESC-50 holdout."""

import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import accuracy_score

from benchmark.kaggle.audio_replay import digest
from studio.audio import classify_audio_embeddings, read_waveform


MODEL_HANDLE = "https://tfhub.dev/google/yamnet/1"


def replay(archive_path, baseline_path):
    import tensorflow as tf
    import tensorflow_hub as hub

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    input_hash = digest(archive_path)
    if (baseline["input_sha256"], baseline["validation_fold"], baseline["holdout_fold"]) != (input_hash, 4, 5):
        raise ValueError("Expected the same ESC-50 input and split as the scratch replay")
    saved_model = Path(hub.resolve(MODEL_HANDLE))
    files = {p.relative_to(saved_model).as_posix(): digest(p)
             for p in sorted(saved_model.rglob("*")) if p.is_file()}
    model_sha256 = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    model = tf.saved_model.load(str(saved_model))
    embeddings = []
    with ZipFile(archive_path) as archive:
        metadata, = [name for name in archive.namelist() if name.endswith("/meta/esc50.csv")]
        prefix = metadata.removesuffix("meta/esc50.csv")
        with archive.open(metadata) as stream:
            rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
        for row in rows:
            with archive.open(prefix + "audio/" + row["filename"]) as stream:
                signal = read_waveform(io.BytesIO(stream.read()), duration=5.0)
            _, encoded, _ = model(tf.convert_to_tensor(signal, dtype=tf.float32))
            embeddings.append(tf.reduce_mean(encoded, axis=0).numpy())
    folds = np.array([int(row["fold"]) for row in rows])
    labels = np.array([row["category"] for row in rows])
    features = np.stack(embeddings)
    result = classify_audio_embeddings(
        features[folds != 5], labels[folds != 5], features[folds == 5],
        np.flatnonzero(folds[folds != 5] == 4),
    )
    predicted = np.array(result["classes"])[result.pop("probabilities").argmax(axis=1)]
    return {
        "dataset": "ESC-50", "holdout_clips": len(predicted), "validation_fold": 4, "holdout_fold": 5,
        "input_sha256": input_hash, "pretrained_model": MODEL_HANDLE, "pretrained_model_sha256": model_sha256,
        "embedding_dimensions": features.shape[1], "tensorflow_version": tf.__version__,
        "holdout_accuracy": accuracy_score(labels[folds == 5], predicted),
        "scratch_validation_accuracy": baseline["validation_scores"][baseline["selected"]],
        "scratch_holdout_accuracy": baseline["holdout_accuracy"],
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("scratch_result", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    print(json.dumps({**replay(args.archive, args.scratch_result),
                      "elapsed_seconds": time.monotonic() - start}, indent=2, allow_nan=False))
