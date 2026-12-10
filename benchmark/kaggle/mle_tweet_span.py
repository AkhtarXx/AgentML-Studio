"""Score extractive sentiment spans on the pinned Tweet Sentiment split."""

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
from studio.span_extraction import TextSpanExtractor, locate_answer


TASK = "tweet-sentiment-extraction"


def jaccard(prediction, answer):
    left = set(prediction.lower().split())
    right = set(answer.lower().split())
    union = left | right
    return len(left & right) / len(union) if union else 1.


def read_inputs(data):
    from sklearn.model_selection import GroupShuffleSplit

    source = data / TASK / "prepared" / "public"
    train = pd.read_csv(source / "train.csv", keep_default_na=False, dtype=str)
    test = pd.read_csv(source / "test.csv", keep_default_na=False, dtype=str)
    sample = pd.read_csv(source / "sample_submission.csv", keep_default_na=False, dtype=str)
    if not test.textID.equals(sample.textID) or not sample.textID.is_unique:
        raise ValueError("The ordered test IDs must match the pinned sample")
    key = train.text.map(lambda text: " ".join(text.lower().split()))
    fit, validation = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=42).split(train, groups=key))
    examples = list(zip(train.text, train.sentiment))
    targets = [locate_answer(text, answer) for text, answer in zip(train.text, train.selected_text)]
    prediction = list(zip(test.text, test.sentiment))
    return train, sample, examples, targets, prediction, fit, validation


def select_candidates(valid, references, sentiments):
    values = list(valid)
    keys = list(values[0])
    scores = {}
    selected = {}
    for label in sorted(set(sentiments)):
        positions = [i for i, sentiment in enumerate(sentiments) if sentiment == label]
        scores[label] = {key: float(np.mean([jaccard(values[i][key], references[i]) for i in positions]))
                         for key in keys}
        selected[label] = max(scores[label], key=scores[label].get)
    aggregate = float(np.mean([jaccard(row[selected[label]], target)
                               for row, label, target in zip(values, sentiments, references, strict=True)]))
    return scores, selected, aggregate


def leaderboard_reference(checkout):
    board = Path("mlebench") / "competitions" / TASK / "leaderboard.csv"
    pointer = subprocess.check_output(["git", "show", f"{PIN}:{board.as_posix()}"], cwd=checkout, text=True)
    expected = next(line.removeprefix("oid sha256:") for line in pointer.splitlines() if line.startswith("oid sha256:"))
    with (checkout / board).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Fetch the pinned leaderboard before grading")
    return float(pd.read_csv(checkout / board, usecols=["score"]).score.max())


def replay(checkout, data, output):
    start = time.monotonic()
    reference = leaderboard_reference(checkout)
    train, sample, examples, targets, prediction, fit, validation = read_inputs(data)

    def train_model(indices):
        return TextSpanExtractor().fit([examples[i] for i in indices], [targets[i] for i in indices])

    fitted = train_model(fit)
    scores, selected, aggregate = select_candidates(
        fitted.predict_candidates([examples[i] for i in validation]),
        train.selected_text.iloc[validation].tolist(), train.sentiment.iloc[validation].tolist(),
    )
    print(f"Sparse validation Jaccard {aggregate:.6f}, {selected}", file=sys.stderr, flush=True)
    final = train_model(range(len(train)))
    predicted = [row[selected[label]] for (_, label), row in zip(prediction, final.predict_candidates(prediction), strict=True)]
    return save_grade(checkout, data, output, sample, predicted, {
        "train_rows": len(train), "prediction_rows": len(prediction),
        "validation_rows": len(validation), "validation_grouped_by_normalized_text": True,
        "aligned_refit_examples": final.training_examples, "validation_jaccard_by_sentiment": scores,
        "selected_by_sentiment": selected, "validation_jaccard": aggregate,
        "validation_full_text_jaccard": float(np.mean([jaccard(examples[i][0], train.selected_text.iloc[i])
                                                       for i in validation])),
        "leaderboard_top_reference": reference, "elapsed_seconds_before_grading": time.monotonic() - start,
    })


def save_grade(checkout, data, output, sample, predicted, report):
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    sample.assign(selected_text=predicted).to_csv(submission, index=False)
    result = grade(checkout, data, submission, TASK)
    with submission.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"competition": TASK, "mle_bench_commit": PIN, "submission_sha256": digest,
            "official_grade": result, **report}


def replay_full_text(checkout, data, output):
    _, sample, _, _, prediction, _, _ = read_inputs(data)
    return save_grade(checkout, data, output, sample, [text.strip() for text, _ in prediction], {
        "method": "full_text", "prediction_rows": len(prediction),
        "leaderboard_top_reference": leaderboard_reference(checkout),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "data", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--full-text", action="store_true")
    args = parser.parse_args()
    run = replay_full_text if args.full_text else replay
    print(json.dumps(run(args.checkout, args.data, args.output), indent=2, allow_nan=False))
