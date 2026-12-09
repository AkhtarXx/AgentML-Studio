"""Score audio on the pinned Speech Commands task and ESC-50's published folds."""

import argparse
import csv
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from benchmark.kaggle.mle_grading import PIN, grade
from studio.audio import classify_audio, group_validation_indices, wav_logmel


SPEECH = "tensorflow-speech-recognition-challenge"


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


def speaker_id(filename):
    return filename.split("_nohash_", 1)[0] if "_nohash_" in filename else f"background:{filename}"


def load_speech(archive_path):
    features, names, partitions = [], [], {}
    with tarfile.open(archive_path, "r|gz") as archive:
        for entry in archive:
            path = PurePosixPath(entry.name)
            if entry.isfile() and path.name in {"validation_list.txt", "testing_list.txt"}:
                with archive.extractfile(entry) as stream:
                    partitions[path.name] = stream.read().decode("utf-8").splitlines()
            if entry.isfile() and entry.name.endswith(".wav"):
                names.append((path.parent.name, path.name))
                with archive.extractfile(entry) as stream:
                    features.append(wav_logmel(io.BytesIO(stream.read())))
    if len(names) != len(set(names)):
        raise ValueError("Speech archive contains duplicate label and filename pairs")
    order = sorted(range(len(names)), key=lambda index: f"{names[index][0]}_{names[index][1]}")
    return np.stack(features)[order], [names[index] for index in order], partitions


def replay_speech(archive_path, checkout, data_dir, output, epochs):
    features, names, _ = load_speech(archive_path)
    labels = np.array([label for label, _ in names])
    speakers = np.array([speaker_id(filename) for _, filename in names])
    # Preserve the pinned upstream random split and its assignment of test IDs.
    fit, test = train_test_split(np.arange(len(names)), test_size=.1, random_state=0)
    ids = [f"clip_{index:08d}.wav" for index in range(len(test))]
    public = data_dir / SPEECH / "prepared" / "public"
    private = data_dir / SPEECH / "prepared" / "private"
    for directory in (public, private, output):
        directory.mkdir(parents=True, exist_ok=True)
    sample = public / "sample_submission.csv"
    answers = private / "test.csv"
    write_csv(sample, ["fname", "label"], zip(ids, ["silence"] * len(ids), strict=True))
    write_csv(answers, ["fname", "label"], zip(ids, labels[test], strict=True))
    if digest(sample, "md5") != "0b22e4798056a81416614ee8aa3c6ae5" or (
        digest(answers, "md5") != "5f4d739491ce2cc9acecaffca9787367"
    ):
        raise ValueError("Speech source did not recreate the pinned MLE-bench split")

    fit_labels, fit_groups = labels[fit], speakers[fit]
    valid = group_validation_indices(fit_labels, fit_groups)
    train_subset = np.setdiff1d(np.arange(len(fit)), valid)
    validation_speaker_overlap = len(set(fit_groups[train_subset]) & set(fit_groups[valid]))
    if validation_speaker_overlap:
        raise ValueError("An audio speaker crossed the inner validation split")
    result = classify_audio(features[fit], fit_labels, features[test], epochs=epochs, validation_indices=valid)
    predicted = np.asarray(result["classes"])[result.pop("probabilities").argmax(axis=1)]
    submission = output / "submission.csv"
    write_csv(submission, ["fname", "label"], zip(ids, predicted, strict=True))
    official = grade(checkout, data_dir, submission, SPEECH)
    known_speakers = set(speakers[fit])
    return {
        "competition": SPEECH, "mle_bench_commit": PIN, "training_clips": len(fit), "prediction_clips": len(test),
        "validation_speaker_overlap": validation_speaker_overlap,
        "holdout_clips_with_training_speaker": sum(speaker in known_speakers for speaker in speakers[test]),
        "input_sha256": digest(archive_path), "submission_sha256": digest(submission),
        "official_grade": official, **result,
    }


def official_speaker_partitions(names, lists):
    # The native word classification protocol uses word clips. The six
    # long background recordings are a separate source for silence augmentation.
    index = {f"{label}/{name}": i for i, (label, name) in enumerate(names) if label != "_background_noise_"}
    selections = []
    for key in ("validation_list.txt", "testing_list.txt"):
        listed = [PurePosixPath(item.strip()).as_posix() for item in lists.get(key, ()) if item.strip()]
        if not listed or len(listed) != len(set(listed)) or set(listed) - index.keys():
            raise ValueError(f"Unexpected WAV membership in {key}")
        selections.append(np.array([index[item] for item in listed]))
    valid, test = selections
    if np.intersect1d(valid, test).size:
        raise ValueError("Official validation and test file lists overlap")
    train = np.setdiff1d(list(index.values()), np.concatenate((valid, test)))
    groups = [{speaker_id(names[i][1]) for i in indices} for indices in (train, valid, test)]
    if not len(train) or any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Native speech partitions must be nonempty and speaker-disjoint")
    return train, valid, test, [len(group) for group in groups]


def replay_speech_groups(archive_path, epochs):
    features, names, lists = load_speech(archive_path)
    train, valid, test, speakers = official_speaker_partitions(names, lists)
    labels = np.array([label for label, _ in names])
    if set(labels[train]) != set(labels[test]):
        raise ValueError("Native training and holdout must have the same speech classes")
    fit = np.concatenate((train, valid))
    result = classify_audio(
        features[fit], labels[fit], features[test], epochs=epochs,
        validation_indices=np.arange(len(train), len(fit)),
    )
    predicted = np.array(result["classes"])[result.pop("probabilities").argmax(axis=1)]
    errors = [accuracy_score(labels[test][labels[test] == label], predicted[labels[test] == label])
              for label in result["classes"]]
    return {
        "dataset": "Speech Commands v0.01 original word split", "input_sha256": digest(archive_path),
        "training_clips": len(train), "validation_clips": len(valid), "holdout_clips": len(test),
        "speakers_by_partition": dict(zip(("train", "validation", "holdout"), speakers, strict=True)),
        "speaker_overlap": 0, "holdout_accuracy": accuracy_score(labels[test], predicted),
        "holdout_macro_accuracy": float(np.mean(errors)), **result,
    }


def replay_esc(archive_path, epochs):
    with ZipFile(archive_path) as archive:
        metadata, = [name for name in archive.namelist() if name.endswith("/meta/esc50.csv")]
        prefix = metadata.removesuffix("meta/esc50.csv")
        with archive.open(metadata) as stream:
            rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
        features = []
        for row in rows:
            with archive.open(prefix + "audio/" + row["filename"]) as stream:
                features.append(wav_logmel(io.BytesIO(stream.read()), duration=5.0))
    if len(rows) != 2000:
        raise ValueError("Expected all five ESC-50 folds")
    folds = np.array([int(row["fold"]) for row in rows])
    labels = np.array([row["category"] for row in rows])
    features = np.stack(features)
    result = classify_audio(
        features[folds != 5], labels[folds != 5], features[folds == 5],
        epochs=epochs, validation_indices=np.flatnonzero(folds[folds != 5] == 4),
    )
    predicted = np.asarray(result["classes"])[result.pop("probabilities").argmax(axis=1)]
    return {
        "dataset": "ESC-50", "train_clips": int(np.sum(folds != 5)), "holdout_clips": len(predicted),
        "validation_fold": 4, "holdout_fold": 5, "holdout_accuracy": accuracy_score(labels[folds == 5], predicted),
        "input_sha256": digest(archive_path), **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    speech = tasks.add_parser("speech")
    speech_groups = tasks.add_parser("speech-groups")
    esc = tasks.add_parser("esc")
    for task in (speech, speech_groups, esc):
        task.add_argument("archive", type=Path)
        task.add_argument("--epochs", type=int, default=3)
    for name in ("checkout", "data_dir", "output"):
        speech.add_argument(name, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    start = time.monotonic()
    if args.task == "speech":
        report = replay_speech(args.archive, args.checkout, args.data_dir, args.output, args.epochs)
    elif args.task == "speech-groups":
        report = replay_speech_groups(args.archive, args.epochs)
    else:
        report = replay_esc(args.archive, args.epochs)
    print(json.dumps({**report, "elapsed_seconds": time.monotonic() - start}, indent=2, allow_nan=False))
