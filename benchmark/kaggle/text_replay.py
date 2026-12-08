"""Evaluate Studio multiclass text classification on the published 20 Newsgroups split."""

import argparse
import json
import platform

import numpy as np
import sklearn
from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import accuracy_score, log_loss

from studio.text import classify_text


def replay(data_home):
    options = {"data_home": data_home, "remove": ("headers", "footers", "quotes"), "shuffle": False}
    train = fetch_20newsgroups(subset="train", **options)
    test = fetch_20newsgroups(subset="test", **options)
    labels = [train.target_names[index] for index in train.target]
    result = classify_text(train.data, labels, test.data)
    probabilities = result.pop("probabilities")
    actual = [test.target_names[index] for index in test.target]
    classes = result["classes"]
    return {
        "dataset": "20 Newsgroups by date", "train_rows": len(labels), "holdout_rows": len(actual),
        "removed": list(options["remove"]), "python": platform.python_version(), "sklearn": sklearn.__version__,
        **result, "holdout_log_loss": log_loss(actual, probabilities, labels=classes),
        "holdout_accuracy": accuracy_score(actual, np.array(classes)[probabilities.argmax(axis=1)]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-home")
    args = parser.parse_args()
    print(json.dumps(replay(args.data_home), indent=2, allow_nan=False))
