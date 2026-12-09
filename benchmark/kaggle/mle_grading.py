"""Run the pinned MLE-bench grader after verifying prepared file fingerprints."""

import json
import math
import subprocess
import sys


PIN = "507f92e1138bb6e40dac5c6ee7a6758e6424bf97"


def grade(checkout, data_dir, submission, task):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if revision != PIN:
        raise ValueError(f"Expected the pinned MLE-bench checkout at {PIN}")
    script = """
import hashlib, json, sys
from pathlib import Path
from mlebench.grade import grade_csv
from mlebench.registry import Registry
from mlebench.utils import load_yaml

task, root, submission = sys.argv[1:]
competition = Registry(Path(root)).get_competition(task)
checksums = load_yaml(competition.checksums)
for partition, directory in [('public', competition.public_dir), ('private', competition.private_dir)]:
    for name, expected in checksums[partition].items():
        with (directory / name).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'md5').hexdigest()
        if actual != expected:
            raise ValueError(f'Prepared {partition}/{name} does not match the pinned benchmark checksum ({actual})')
print(json.dumps(grade_csv(Path(submission), competition).to_dict()))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, task, str(data_dir), str(submission)],
        cwd=checkout, capture_output=True, text=True, encoding="utf-8",
    )
    if completed.returncode:
        raise RuntimeError(f"MLE-bench grading failed:\n{completed.stderr.strip()}")
    report = json.loads(completed.stdout)
    if (report["competition_id"] != task or not report["valid_submission"] or
            report["score"] is None or not math.isfinite(report["score"])):
        raise ValueError("MLE-bench did not return a valid score for the submitted competition")
    report.pop("submission_path", None)
    return report
