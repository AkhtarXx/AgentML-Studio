"""Replay English and Russian text normalization with ordered streamed tokens."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

from benchmark.kaggle.mle_grading import PIN, grade
from studio.text_normalization import TokenNormalizer, read_sentences


LANGUAGES = {"en": "english", "ru": "russian"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def holdout_diagnostics(sample, answers, submission):
    with sample.open(encoding="utf-8", newline="") as raw, answers.open(encoding="utf-8", newline="") as labels, (
        submission.open(encoding="utf-8", newline="")
    ) as predictions:
        total = unchanged = changed_correct = unchanged_correct = 0
        for before, actual, estimate in zip(csv.DictReader(raw), csv.DictReader(labels),
                                            csv.DictReader(predictions), strict=True):
            if not before["id"] == actual["id"] == estimate["id"]:
                raise ValueError("Diagnostic input, labels and predictions must have identical IDs in order")
            total += 1
            match = estimate["after"] == actual["after"]
            if before["after"] == actual["after"]:
                unchanged += 1
                unchanged_correct += match
            else:
                changed_correct += match
    return {
        "holdout_identity_accuracy": unchanged / total, "holdout_changed_tokens": total - unchanged,
        "holdout_changed_accuracy": changed_correct / (total - unchanged) if total != unchanged else None,
        "holdout_unchanged_accuracy": unchanged_correct / unchanged if unchanged else None,
    }


def replay(language, checkout, data_dir, output):
    task = f"text-normalization-challenge-{LANGUAGES[language]}-language"
    root = data_dir / task / "prepared"
    train = root / "public" / f"{language}_train.csv.zip"
    test = root / "public" / f"{language}_test_2.csv.zip"
    normalizer = TokenNormalizer(language)
    print(f"Reading training sentences for {language}", file=sys.stderr, flush=True)
    report = normalizer.fit(train)
    print(f"{language} selected {report['selected']}", file=sys.stderr, flush=True)
    output.mkdir(exist_ok=True, parents=True)
    submission = output / "submission.csv"
    prediction_rows, prediction_sentences = 0, 0
    with (root / "private" / "sample_submission.csv").open(encoding="utf-8", newline="") as expected, (
        submission.open("w", encoding="utf-8", newline="")
    ) as stream:
        sample = csv.DictReader(expected)
        writer = csv.writer(stream, lineterminator="\n", quoting=csv.QUOTE_NONNUMERIC)
        writer.writerow(["id", "after"])
        for sentence, rows in read_sentences(test):
            prediction_sentences += 1
            tokens = [row[1] for row in rows]
            normalized = normalizer.predict_sentence(tokens)
            for (token_id, before), after in zip(rows, normalized, strict=True):
                identifier = f"{sentence}_{token_id}"
                row = next(sample, None)
                if row is None or row["id"] != identifier or row["after"] != before:
                    raise ValueError("Public tokens and the pinned unchanged-token submission must match exactly")
                writer.writerow([identifier, after])
                prediction_rows += 1
        if next(sample, None) is not None:
            raise ValueError("Public tokens did not cover the complete holdout")
    official = grade(checkout, data_dir, submission, task)
    diagnostics = holdout_diagnostics(root / "private" / "sample_submission.csv",
                                      root / "private" / "answers.csv", submission)
    return {
        "competition": task, "mle_bench_commit": PIN, "language": language,
        "prediction_rows": prediction_rows, "prediction_sentences": prediction_sentences,
        "input_sha256": {p.name: sha256(p) for p in (train, test)},
        "submission_sha256": sha256(submission), "official_grade": official, **diagnostics, **report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=LANGUAGES)
    for name in ("checkout", "data_dir", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    start = time.monotonic()
    result = replay(args.language, args.checkout, args.data_dir, args.output)
    if sys.platform == "linux":
        import resource

        result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({**result, "elapsed_seconds": time.monotonic() - start}, indent=2, allow_nan=False))
