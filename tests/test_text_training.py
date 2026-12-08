import csv
import json

import numpy as np
import pytest

from benchmark.kaggle.mle_text import write_submission
from studio.cli import main
from studio.text import classify_text


def test_text_selection_and_cli_preserve_labels_and_prediction_ids(tmp_path):
    pytest.importorskip("sklearn")
    sentences = {
        "space": "planet spacecraft orbit lunar",
        "food": "bread oven flour recipe",
        "sport": "league match tournament goal",
    }
    training = [(f"{stem} {i}", group) for group, stem in sentences.items() for i in range(15)]
    documents, labels = zip(*training)
    one = classify_text(documents, labels, ["planet lunar"])
    two = classify_text(documents, labels, ["completely unrelated"])
    assert one["validation_log_loss"] == two["validation_log_loss"]
    assert one["classes"] == ["food", "space", "sport"]
    np.testing.assert_allclose(one["probabilities"].sum(axis=1), 1)
    assert one["classes"][one["probabilities"][0].argmax()] == "space"

    train, predict, output = (tmp_path / name for name in ("train.csv", "test.csv", "output.json"))
    with train.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["message", "topic"])
        writer.writerows(training)
    predict.write_text("key,message\n001,planet orbit\n009,bread recipe\n", encoding="utf-8")
    assert main(["--root", str(tmp_path / "lake"), "text-train", "--train", str(train),
                 "--predict", str(predict), "--text-column", "message", "--target", "topic",
                 "--id", "key", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["prediction_ids"] == ["001", "009"]


def test_submission_reorders_ids_and_class_columns(tmp_path):
    sample = tmp_path / "sample.csv"
    out = tmp_path / "submission.csv"
    sample.write_text("id,z,a\n02,0.5,0.5\n01,0.5,0.5\n", encoding="utf-8")
    prediction = {
        "classes": ["a", "z"], "prediction_ids": ["01", "02"],
        "probabilities": [[.8, .2], [.3, .7]],
    }
    write_submission(sample, prediction, out)
    assert out.read_text() == "id,z,a\n02,0.7,0.3\n01,0.2,0.8\n"
    with pytest.raises(ValueError, match="IDs"):
        write_submission(sample, {**prediction, "prediction_ids": ["01", "03"]}, out)


def test_binary_text_chooses_the_highest_auc():
    pytest.importorskip("sklearn")
    training = ["orbit planet galaxy"] * 10 + ["bread flour baking"] * 10
    result = classify_text(training, ["a"] * 10 + ["b"] * 10, ["baking flour"], metric="roc_auc")
    scores = result["validation_roc_auc"]
    assert scores["class_prior"] == .5
    assert scores[result["selected"]] == max(scores.values()) == 1.
