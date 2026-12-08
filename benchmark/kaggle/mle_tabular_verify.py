"""Audit effective tabular inputs against the exact prepared Kaggle archive."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from benchmark.kaggle.mle_large_tabular import CHECKSUMS, TASK, digest, grade
from benchmark.kaggle.mle_grading import PIN


def compare_columns(exact, reconstructed):
    differences = {}
    for original, mirror in zip(pd.read_csv(exact, chunksize=40_000),
                                pd.read_csv(reconstructed, chunksize=40_000), strict=True):
        if not original.columns.equals(mirror.columns) or len(original) != len(mirror):
            raise ValueError("Prepared files have different schemas or row counts")
        for name in original:
            left, right = original[name], mirror[name]
            if name in {"id", "target"}:
                equal = left.to_numpy() == right.to_numpy()
            elif is_numeric_dtype(left) and is_numeric_dtype(right):
                a, b = (col.to_numpy(dtype=np.float32, na_value=np.nan) for col in (left, right))
                equal = (a == b) | (np.isnan(a) & np.isnan(b))
            elif not is_numeric_dtype(left) and not is_numeric_dtype(right):
                a, b = left.astype("string"), right.astype("string")
                equal = ((a == b) | (a.isna() & b.isna())).fillna(False).to_numpy(dtype=bool)
            else:
                equal = np.zeros(len(left), dtype=bool)
            count = int(np.count_nonzero(~equal))
            if count:
                differences[name] = differences.get(name, 0) + count
    return differences


def audit(checkout, exact_data, reconstruction, submissions):
    prepared = exact_data / TASK / "prepared"
    reconstructed = reconstruction / TASK / "prepared"
    fingerprints = {name: digest(prepared / name) for name in CHECKSUMS}
    if fingerprints != CHECKSUMS:
        raise ValueError("Exact mirror failed the official checksums")
    counts = {name: compare_columns(prepared / name, reconstructed / name)
              for name in ("public/train.csv", "public/test.csv")}
    report = {"competition": TASK, "mle_bench_commit": PIN, "prepared_md5": fingerprints,
              "input_mismatch_counts": counts, "effective_inputs_match": not any(counts.values())}
    if report["effective_inputs_match"]:
        report["results"] = [
            {"name": submission.parent.name, "submission_sha256": digest(submission, "sha256"),
             "official_grade": grade(checkout, exact_data, submission, TASK)}
            for submission in submissions
        ]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "exact_data", "reconstruction"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("submissions", nargs="*", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    print(json.dumps(audit(args.checkout, args.exact_data, args.reconstruction, args.submissions),
                     indent=2, allow_nan=False))
