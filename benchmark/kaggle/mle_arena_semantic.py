"""Evaluate frozen paired text embeddings on the Arena preference split."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.kaggle.mle_arena_preference import (
    INPUTS, PROBABILITIES, TASK, TEMPERATURES, grade_prediction, grouped_validation, read_pairs, with_temperature,
)
from benchmark.kaggle.mle_grading import PIN
from benchmark.kaggle.mle_tweet_bert import MODEL, MODEL_PIN, MODEL_SHA256
from studio.pair_text_embeddings import embedding_comparison, response_embeddings
from studio.pairwise_preference import SWAPPED_CLASSES, pair_features, symmetrized


def replay(checkout, data, output, model_path, sample_size, threads):
    from sklearn.metrics import log_loss
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    start = time.monotonic()
    if sample_size < 1:
        raise ValueError("Sample size must be positive")
    with (model_path / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Expected pinned compact BERT weights")
    public = data / TASK / "prepared" / "public"
    train = pd.read_csv(public / "train.csv", usecols=[*INPUTS, *PROBABILITIES], keep_default_na=False)
    test = pd.read_csv(public / "test.csv", usecols=["id", *INPUTS], keep_default_na=False)
    sample = pd.read_csv(public / "sample_submission.csv", usecols=["id"])
    if not test.id.equals(sample.id) or not sample.id.is_unique:
        raise ValueError("The test rows must match ordered submission IDs")
    labels = train[PROBABILITIES].to_numpy().argmax(axis=1)
    pairs = read_pairs(train)
    fit, valid, _ = grouped_validation(pairs)
    chosen = np.random.default_rng(42).choice(fit, min(sample_size, len(fit)), replace=False)
    test_pairs = read_pairs(test)
    inputs = [pairs[i] for i in np.r_[chosen, valid]] + test_pairs
    style, _ = pair_features(inputs, lexical=False)
    answers = response_embeddings(inputs, model_path, threads=threads)
    print(f"Encoded {len(inputs):,} paired responses", flush=True, file=sys.stderr)
    representations = embedding_comparison(answers, style)
    size = len(chosen)
    validation_stop = size + len(valid)
    y = labels[chosen]

    def fit_model(views):
        model = make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(96, 32), batch_size=384, alpha=.001, max_iter=20, random_state=42,
        ))
        return model.fit(np.concatenate([values[:size] for values in views]), np.r_[y, SWAPPED_CLASSES[y]])

    candidates = {"style_mlp": style, "frozen_bert_mlp": representations}
    scores, predictions = {}, {}
    for name, matrix in candidates.items():
        model = fit_model(matrix)
        probs = symmetrized(*(model.predict_proba(view[size:validation_stop]) for view in matrix))
        scores[name] = {str(t): float(log_loss(labels[valid], with_temperature(probs, t), labels=[0, 1, 2]))
                        for t in TEMPERATURES}
        predictions[name] = symmetrized(*(model.predict_proba(view[validation_stop:]) for view in matrix))
    best, method, temperature = min((loss, model_name, float(t)) for model_name, values in scores.items()
                                     for t, loss in values.items())
    official, fingerprint = grade_prediction(checkout, data, output, sample.id,
                                              with_temperature(predictions[method], temperature))
    return {
        "competition": TASK, "mle_bench_commit": PIN, "official_grade": official, "submission_sha256": fingerprint,
        "encoder": MODEL, "encoder_revision": MODEL_PIN, "encoder_weights_sha256": MODEL_SHA256,
        "selected": method, "temperature": temperature, "validation_log_loss": best, "validation_candidates": scores,
        "fit_pairs": len(chosen), "validation_pairs": len(valid), "prediction_pairs": len(test_pairs),
        "pair_feature_count": representations[0].shape[1], "elapsed_seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "data", "output", "model_path"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--sample-size", type=int, default=16000)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(replay(args.checkout, args.data, args.output, args.model_path, args.sample_size, args.threads),
                     indent=2, allow_nan=False))
