"""Grade response-order-invariant Chatbot Arena preference probabilities."""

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
from studio.pairwise_preference import PairwisePreference, PreferencePair, SWAPPED_CLASSES, pair_features


TASK = "lmsys-chatbot-arena"
PROBABILITIES = ["winner_model_a", "winner_model_b", "winner_tie"]
INPUTS = ["prompt", "response_a", "response_b"]
TEMPERATURES = (.8, 1., 1.25, 1.6)


def turns(value):
    if not value.strip():
        return ()
    parts = json.loads(value)
    if parts is None:
        return ()
    if not isinstance(parts, list) or any(not isinstance(part, str) and part is not None for part in parts):
        raise ValueError("A conversation field must be a JSON list of strings or nulls")
    return tuple(part if part is not None else "" for part in parts)


def prompt_key(parts):
    return next((" ".join(part.lower().split()) for part in parts if part.strip()), "")


def read_pairs(table):
    return [PreferencePair(*(turns(cell) for cell in row)) for row in table[INPUTS].itertuples(index=False, name=None)]


def grouped_validation(pairs):
    from sklearn.model_selection import GroupShuffleSplit

    unique = {}
    groups = np.array([unique.setdefault(prompt_key(pair.prompt), len(unique)) for pair in pairs])
    train, valid = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=42).split(groups, groups=groups))
    return train, valid, unique


def with_temperature(probs, temperature):
    adjusted = np.power(np.clip(probs, 1e-12, 1.), 1. / temperature)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def leaderboard_reference(checkout):
    board = Path("mlebench") / "competitions" / TASK / "leaderboard.csv"
    pointer = subprocess.check_output(["git", "show", f"{PIN}:{board.as_posix()}"], cwd=checkout, text=True)
    expected = next(line.removeprefix("oid sha256:") for line in pointer.splitlines() if line.startswith("oid sha256:"))
    with (checkout / board).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Fetch the pinned leaderboard before grading")
    return float(pd.read_csv(checkout / board, usecols=["score"]).score.min())


def grade_prediction(checkout, data, output, ids, probabilities):
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    pd.DataFrame(probabilities, columns=PROBABILITIES).assign(id=ids.to_numpy())[
        ["id", *PROBABILITIES]
    ].to_csv(submission, index=False)
    official = grade(checkout, data, submission, TASK)
    with submission.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return official, digest


def prompt_holdout_metrics(data, ids, probabilities, seen_prompt):
    """Diagnose the scored replay after the official grader verifies its inputs."""
    from sklearn.metrics import log_loss

    answers = pd.read_csv(data / TASK / "prepared" / "private" / "answers.csv",
                          usecols=["id", *PROBABILITIES]).set_index("id", verify_integrity=True)
    labels = answers.loc[ids, PROBABILITIES].to_numpy().argmax(axis=1)
    return {
        name: {"pairs": int(mask.sum()), "log_loss": float(log_loss(labels[mask], probabilities[mask], labels=[0, 1, 2]))}
        for name, mask in (("seen_first_prompt", seen_prompt), ("unseen_first_prompt", ~seen_prompt)) if mask.any()
    }


def rewardbench_transfer(path, model, selected, temperature, source_prompts):
    if path is None:
        return None
    table = pd.read_parquet(path, columns=["prompt", "chosen", "rejected", "subset"])
    if not table[["prompt", "chosen", "rejected", "subset"]].map(lambda value: isinstance(value, str)).all().all():
        raise ValueError("RewardBench must contain prompt, chosen and rejected text")
    records = [PreferencePair((prompt,), (chosen,), (rejected,))
               for prompt, chosen, rejected in table[["prompt", "chosen", "rejected"]].itertuples(index=False, name=None)]
    keep = np.array([prompt_key(pair.prompt) not in source_prompts for pair in records])
    if not keep.any():
        raise ValueError("No independent RewardBench prompts remain")
    pairs = [pair for pair, accepted in zip(records, keep, strict=True) if accepted]
    probs = with_temperature(model.predict_candidates(pair_features(pairs))[selected], temperature)
    score = (probs[:, 0] > probs[:, 1]).astype(float) + .5 * (probs[:, 0] == probs[:, 1])
    lengths = np.array([len(pair.answer_a[0]) - len(pair.answer_b[0]) for pair in pairs])
    length_score = (lengths > 0).astype(float) + .5 * (lengths == 0)
    labels = table.loc[keep, "subset"].to_numpy()
    with path.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "dataset": "RewardBench v1 filtered", "source": "https://huggingface.co/datasets/allenai/reward-bench",
        "input_sha256": fingerprint, "source_rows": len(records), "evaluated_pairs": len(pairs),
        "exact_prompt_exclusions": int((~keep).sum()), "pair_accuracy": float(np.mean(score)),
        "longer_answer_accuracy": float(np.mean(length_score)),
        "subsets": {key: {"pairs": int(np.count_nonzero(labels == key)), "accuracy": float(np.mean(score[labels == key]))}
                    for key in sorted(set(labels))},
    }


def replay(checkout, data, output, rewardbench, rounds, threads):
    from sklearn.metrics import log_loss

    start = time.monotonic()
    source = data / TASK / "prepared" / "public"
    train = pd.read_csv(source / "train.csv", usecols=["id", *INPUTS, *PROBABILITIES], keep_default_na=False)
    test = pd.read_csv(source / "test.csv", usecols=["id", *INPUTS], keep_default_na=False)
    sample = pd.read_csv(source / "sample_submission.csv", usecols=["id"])
    if (not train.id.is_unique or not test.id.is_unique or not test.id.equals(sample.id)
            or test.id.isin(train.id).any()):
        raise ValueError("Expected disjoint unique training and submission IDs")
    one_hot = train[PROBABILITIES].to_numpy()
    if not np.isin(one_hot, [0, 1]).all() or not (one_hot.sum(axis=1) == 1).all():
        raise ValueError("Expected exactly one outcome per pair")
    target = one_hot.argmax(axis=1)
    train_pairs, test_pairs = read_pairs(train), read_pairs(test)
    del train, test
    fit, valid, unique = grouped_validation(train_pairs)
    train_features = pair_features(train_pairs)
    print(f"Prepared {len(train_pairs):,} benchmark pairs", file=sys.stderr, flush=True)
    comparator = PairwisePreference(rounds=rounds, threads=threads)
    comparator.fit(train_features, target, fit)
    candidate_scores = {}
    for name, probs in comparator.predict_candidates(train_features, valid).items():
        candidate_scores[name] = {
            str(temperature): float(log_loss(target[valid], with_temperature(probs, temperature), labels=[0, 1, 2]))
            for temperature in (TEMPERATURES if name != "class_prior" else (1.,))
        }
    best = [(loss, name, float(temperature)) for name, values in candidate_scores.items() for temperature, loss in values.items()]
    validation_loss, selected, temperature = min(best)
    print(f"Selected {selected} at temperature {temperature:g}, validation log loss {validation_loss:.6f}",
          file=sys.stderr, flush=True)
    comparator.fit(train_features, target, np.arange(len(train_pairs)))
    del train_features
    test_features = pair_features(test_pairs)
    predicted = comparator.predict_candidates(test_features)
    probability = with_temperature(predicted[selected], temperature)
    reversed_features = tuple(view[::-1] for view in test_features)
    swapped = with_temperature(comparator.predict_candidates(reversed_features)[selected], temperature)
    swap_error = float(np.max(np.abs(probability - swapped[:, SWAPPED_CLASSES])))
    if not np.isfinite(probability).all() or swap_error > 1e-12:
        raise ValueError("Preference predictions do not preserve response-order symmetry")
    official, digest = grade_prediction(checkout, data, output, sample.id, probability)
    prior_grade, _ = grade_prediction(checkout, data, output / "prior", sample.id, predicted["class_prior"])
    transfer = rewardbench_transfer(rewardbench, comparator, selected, temperature, unique)
    seen = np.array([prompt_key(pair.prompt) in unique for pair in test_pairs])
    return {
        "competition": TASK, "mle_bench_commit": PIN, "submission_sha256": digest,
        "training_pairs": len(train_pairs), "prediction_pairs": len(test_pairs), "validation_pairs": len(valid),
        "validation_split_unit": "normalized first nonblank prompt", "rounds": rounds, "selected": selected,
        "temperature": temperature, "validation_log_loss": validation_loss, "validation_candidates": candidate_scores,
        "holdout_prompts_present_in_train": int(seen.sum()),
        "holdout_prompt_slices": prompt_holdout_metrics(data, sample.id, probability, seen),
        "max_swapped_probability_error": swap_error, "official_grade": official,
        "official_prior_log_loss": prior_grade["score"], "leaderboard_top_reference": leaderboard_reference(checkout),
        "rewardbench_transfer": transfer, "elapsed_seconds": time.monotonic() - start,
    }


def transfer_replay(data, rewardbench, arena_report, threads):
    """Reproduce the selected Arena fit and evaluate external preference pairs."""
    report = json.loads(arena_report.read_text())
    if (report["competition"] != TASK or report["mle_bench_commit"] != PIN
            or not report["official_grade"]["valid_submission"]):
        raise ValueError("Expected a valid Arena benchmark report")
    training_path = data / TASK / "prepared" / "public" / "train.csv"
    with training_path.open("rb") as stream:
        expected = "e11dec14f6fc839a97fb21abcaebdaa4"
        if hashlib.file_digest(stream, "md5").hexdigest() != expected:
            raise ValueError("Arena transfer training requires the pinned training CSV")
    data_frame = pd.read_csv(training_path, usecols=[*INPUTS, *PROBABILITIES], keep_default_na=False)
    pairs = read_pairs(data_frame)
    if len(pairs) != report["training_pairs"]:
        raise ValueError("Arena transfer needs the same full training set")
    outcomes = data_frame[PROBABILITIES].to_numpy().argmax(axis=1)
    del data_frame
    model = PairwisePreference(rounds=report["rounds"], threads=threads)
    model.fit(pair_features(pairs), outcomes, np.arange(len(pairs)))
    external = rewardbench_transfer(rewardbench, model, report["selected"], report["temperature"],
                                    {prompt_key(pair.prompt) for pair in pairs})
    return {**external, "arena_selected": report["selected"], "arena_temperature": report["temperature"],
            "arena_submission_sha256": report["submission_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "data", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--rewardbench", type=Path)
    parser.add_argument("--transfer-report", type=Path)
    parser.add_argument("--rounds", type=int, default=250)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.transfer_report and not args.rewardbench:
        parser.error("--transfer-report requires --rewardbench")
    report = (transfer_replay(args.data, args.rewardbench, args.transfer_report, args.threads)
              if args.transfer_report else replay(args.checkout, args.data, args.output, args.rewardbench,
                                                   args.rounds, args.threads))
    if sys.platform == "linux":
        import resource

        report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(report, indent=2, allow_nan=False))
