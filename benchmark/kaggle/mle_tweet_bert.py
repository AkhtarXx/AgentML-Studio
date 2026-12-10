"""Compare fine-tuned compact BERT with the sparse tweet span baseline."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

from benchmark.kaggle.mle_grading import PIN
from benchmark.kaggle.mle_tweet_span import TASK, read_inputs, save_grade, select_candidates
from studio.bert_span_extraction import BertSpanExtractor


MODEL = "google/bert_uncased_L-2_H-128_A-2"
MODEL_PIN = "30b0a37ccaaa32f332884b96992754e246e48c5f"
MODEL_SHA256 = "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414"


def replay(checkout, data, output, sparse_report_path, sparse_submission, model_path, *, epochs, batch_size, threads):
    start = time.monotonic()
    model_file = model_path / "model.safetensors"
    with model_file.open("rb") as stream:
        pretrained_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if pretrained_sha256 != MODEL_SHA256:
        raise ValueError("The BERT weights must match the pinned model revision")
    train, sample, examples, targets, prediction, fit, validation = read_inputs(data)
    model = BertSpanExtractor(model_path, threads=threads)
    model.fit([examples[i] for i in fit], [targets[i] for i in fit], epochs=epochs, batch_size=batch_size,
              observer=lambda epoch, loss: print(f"Compact BERT epoch {epoch} training loss {loss:.5f}",
                                                 file=sys.stderr, flush=True))
    references = train.selected_text.iloc[validation].tolist()
    labels = train.sentiment.iloc[validation].tolist()
    neural_scores, _, neural_validation = select_candidates(
        model.predict_candidates([examples[i] for i in validation], batch_size=batch_size), references, labels,
    )
    baseline = json.loads(sparse_report_path.read_text())
    with sparse_submission.open("rb") as stream:
        sparse_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if (baseline["competition"] != TASK or baseline["mle_bench_commit"] != PIN
            or baseline["submission_sha256"] != sparse_sha256 or not baseline["official_grade"]["valid_submission"]):
        raise ValueError("Sparse report and prediction file must form a valid pinned replay")
    sparse = pd.read_csv(sparse_submission, keep_default_na=False, dtype=str)
    if not sparse.textID.equals(sample.textID) or len(validation) != baseline["validation_rows"]:
        raise ValueError("Sparse baseline must use the same IDs and validation sample")
    merged = {label: {**baseline["validation_jaccard_by_sentiment"][label], **scores}
              for label, scores in neural_scores.items()}
    selected = {label: max(scores, key=scores.get) for label, scores in merged.items()}
    combined_validation = sum(merged[label][selected[label]] for label in labels) / len(labels)
    print(f"Validation Jaccard {combined_validation:.6f}, {selected}", file=sys.stderr, flush=True)
    predicted = sparse.selected_text.tolist()
    neural_indices = [i for i, (_, sentiment) in enumerate(prediction) if selected[sentiment].startswith("bert_")]
    for i, row in zip(neural_indices, model.predict_candidates([prediction[i] for i in neural_indices],
                                                              batch_size=batch_size), strict=True):
        predicted[i] = row[selected[prediction[i][1]]]
    return save_grade(checkout, data, output, sample, predicted, {
        "model": MODEL, "model_revision": MODEL_PIN, "pretrained_sha256": pretrained_sha256, "epochs": epochs,
        "fit_rows": len(fit), "aligned_neural_fit_rows": model.training_examples, "validation_rows": len(validation),
        "prediction_rows": len(prediction), "neural_prediction_rows": len(neural_indices),
        "neural_only_validation_jaccard": neural_validation,
        "validation_jaccard_by_sentiment": merged, "selected_by_sentiment": selected,
        "validation_jaccard": combined_validation, "sparse_official_jaccard": baseline["official_grade"]["score"],
        "leaderboard_top_reference": baseline["leaderboard_top_reference"],
        "elapsed_seconds_before_grading": time.monotonic() - start,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "data", "output", "sparse_report", "sparse_submission", "model_path"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(replay(args.checkout, args.data, args.output, args.sparse_report, args.sparse_submission,
                            args.model_path, epochs=args.epochs, batch_size=args.batch_size, threads=args.threads),
                     indent=2, allow_nan=False))
