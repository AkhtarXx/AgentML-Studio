import json

import numpy as np
import pytest

from studio.cli import main
from studio.multiclass import classify_numeric


def test_multiclass_selection_handles_missing_data_and_seals_prediction_rows():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(17)
    train = np.repeat(np.eye(3) * 8, 25, axis=0) + rng.normal(0, .25, (75, 3))
    train[3, 0] = np.nan
    labels = np.repeat(["alpha", "beta", "gamma"], 25)
    one = classify_numeric(train, labels, [[8., 0., 0.]])
    two = classify_numeric(train, labels, [[0., 0., 8.]])
    assert one["validation_log_loss"] == two["validation_log_loss"]
    assert one["classes"] == ["alpha", "beta", "gamma"]
    assert one["probabilities"].argmax() == 0
    assert two["probabilities"].argmax() == 2
    np.testing.assert_allclose(one["probabilities"].sum(axis=1), 1.)


def test_multiclass_cli_exports_probability_rows_by_id(tmp_path):
    pytest.importorskip("sklearn")
    train, predict, output = (tmp_path / name for name in ("train.csv", "predict.csv", "result.json"))
    rows = [(i, label, i % 3, i % 7) for i, label in enumerate(["a", "b", "c"] * 9)]
    train.write_text("id,label,x,y\n" + "".join(f"{i},{label},{x},{y}\n" for i, label, x, y in rows))
    predict.write_text("id,x,y\n001,2,NA\n002,1,4\n")
    assert main(["--root", str(tmp_path / "lake"), "multiclass-train", "--train", str(train),
                 "--predict", str(predict), "--target", "label", "--id", "id",
                 "--features", "x", "y", "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["prediction_ids"] == ["001", "002"]
    assert result["classes"] == ["a", "b", "c"]
