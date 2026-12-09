"""Benchmark periodic geometry on both published NOMAD splits and Matbench JDFT2D."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import read
from sklearn.metrics import mean_absolute_error, root_mean_squared_log_error

from benchmark.kaggle.mle_grading import PIN, grade
from studio.crystal import crystal_feature_sets, predict_crystal_properties


TASK = "nomad2018-predict-transparent-conductors"
TARGETS = ["formation_energy_ev_natom", "bandgap_energy_ev"]


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def geometry_fingerprint(directory, identifiers):
    aggregate = hashlib.sha256()
    for identifier in identifiers:
        digest = fingerprint(directory / str(identifier) / "geometry.xyz")
        aggregate.update(f"{identifier} {digest}\n".encode())
    return aggregate.hexdigest()


def inputs(csv, geometry, *, include_targets):
    table = pd.read_csv(csv, usecols=lambda column: include_targets or column not in TARGETS)
    if table.id.isna().any() or not table.id.is_unique:
        raise ValueError("Expected nonmissing unique material IDs")
    fields = table.drop(columns=["id", *TARGETS], errors="ignore").to_dict(orient="records")
    matrices = crystal_feature_sets(fields, (read(geometry / str(identifier) / "geometry.xyz", format="aims")
                                             for identifier in table.id))
    return table, matrices


def nomad(training, test, metric_grade, output):
    start = time.monotonic()
    train, x = inputs(training / "train.csv", training / "train", include_targets=True)
    predict, unseen = inputs(test / "test.csv", test / "test", include_targets=False)
    print(f"Encoded {len(train):,} training and {len(predict):,} holdout crystals", file=sys.stderr, flush=True)
    result = predict_crystal_properties(x, train[TARGETS], unseen, threads=1)
    estimates = result.pop("predictions")
    output.mkdir(exist_ok=True, parents=True)
    submission = output / "submission.csv"
    pd.DataFrame(estimates, columns=TARGETS).assign(id=predict.id)[["id", *TARGETS]].to_csv(submission, index=False)
    return {
        "targets": TARGETS, "training_rows": len(train), "prediction_rows": len(predict),
        "input_sha256": {
            "train.csv": fingerprint(training / "train.csv"), "test.csv": fingerprint(test / "test.csv"),
            "train_geometry": geometry_fingerprint(training / "train", train.id),
            "test_geometry": geometry_fingerprint(test / "test", predict.id),
        },
        "submission_sha256": fingerprint(submission), **result, **metric_grade(submission),
        "elapsed_seconds": time.monotonic() - start,
    }


def original_grade(root, submission):
    answers = pd.read_csv(root / "labeled_test.csv").set_index("id", verify_integrity=True)
    actual = pd.read_csv(submission).set_index("id", verify_integrity=True)
    if set(actual.index) != set(answers.index):
        raise ValueError("Published holdout IDs differ from predictions")
    target_scores = {name: root_mean_squared_log_error(answers.loc[actual.index, name], actual[name]) for name in TARGETS}
    return {"rmsle_by_target": target_scores, "mean_rmsle": float(np.mean(list(target_scores.values())))}


def atoms_from_matbench(structure):
    sites = structure["sites"]
    if any(len(site["species"]) != 1 or not np.isclose(site["species"][0]["occu"], 1) for site in sites):
        raise ValueError("This crystal descriptor requires ordered, fully occupied sites")
    return Atoms(symbols=[site["species"][0]["element"] for site in sites],
                 scaled_positions=[site["abc"] for site in sites], cell=structure["lattice"]["matrix"], pbc=True)


def jdft2d(source, splits_path):
    start = time.monotonic()
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        dataset = json.load(stream)
    if dataset["columns"] != ["structure", "exfoliation_en"] or len(dataset["data"]) != 636:
        raise ValueError("Expected the published Matbench JDFT2D dataset")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))["splits"]["matbench_jdft2d"]
    structures, labels = zip(*dataset["data"], strict=True)
    matrices = crystal_feature_sets(({} for _ in structures), (atoms_from_matbench(item) for item in structures))
    positions = {f"mb-jdft2d-{index + 1:03d}": index for index in range(636)}
    scores = {}
    held_out = []
    for name, split in splits.items():
        print(f"Evaluating JDFT2D {name}", file=sys.stderr, flush=True)
        fit, test = ([positions[identifier] for identifier in split[key]] for key in ("train", "test"))
        if set(fit) & set(test) or len(fit) + len(test) != 636:
            raise ValueError("Published Matbench folds must partition all crystal records")
        held_out.extend(test)
        training, prediction = ({key: [rows[i] for i in partition] for key, rows in matrices.items()}
                                for partition in (fit, test))
        result = predict_crystal_properties(training, [labels[i] for i in fit], prediction, metric="mae", threads=1)
        estimates = result.pop("predictions").ravel()
        targets = [labels[i] for i in test]
        scores[name] = {**result, "prediction_rows": len(test), "mae_mev_per_atom": mean_absolute_error(targets, estimates),
                        "median_mae_mev_per_atom": mean_absolute_error(targets, np.full(len(test), np.median([labels[i] for i in fit])))}
    if sorted(held_out) != list(range(636)):
        raise ValueError("Matbench test folds do not cover each crystal once")
    return {
        "dataset": "matbench_jdft2d", "folds": scores,
        "mean_fold_mae_mev_per_atom": float(np.mean([row["mae_mev_per_atom"] for row in scores.values()])),
        "mean_fold_median_mae_mev_per_atom": float(np.mean([row["median_mae_mev_per_atom"] for row in scores.values()])),
        "input_sha256": {p.name: fingerprint(p) for p in (source, splits_path)}, "elapsed_seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="mode", required=True)
    for choice, fields in (("mle", ("checkout", "data_dir", "output")),
                           ("original", ("repository", "output")),
                           ("jdft2d", ("dataset", "splits"))):
        command = subcommands.add_parser(choice)
        for field in fields:
            command.add_argument(field, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    if args.mode == "jdft2d":
        report = jdft2d(args.dataset, args.splits)
    elif args.mode == "original":
        pin = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repository, text=True).strip()
        report = nomad(args.repository, args.repository, lambda path: original_grade(args.repository, path), args.output)
        report.update(competition=TASK, protocol="original Kaggle holdout", source_commit=pin)
    else:
        public = args.data_dir / TASK / "prepared" / "public"
        report = nomad(public, public, lambda path: {"official_grade": grade(args.checkout, args.data_dir, path, TASK)},
                       args.output)
        report.update(competition=TASK, mle_bench_commit=PIN)
    print(json.dumps(report, indent=2, allow_nan=False))
