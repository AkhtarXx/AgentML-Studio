import numpy as np
import pytest

from studio.multiclass_histogram import classify_histogram, load_numeric_csv


def test_large_csv_keeps_literal_ids_and_labels(tmp_path):
    pytest.importorskip("pandas")
    source = tmp_path / "input.csv"
    source.write_text("id,kind,b,a,ignored\n001,01,3,1,0\nNA,NA,4,,0\n", encoding="utf-8")
    matrix, ids, labels = load_numeric_csv(source, ["a", "b"], "id", "kind")
    assert matrix.dtype == np.float32
    np.testing.assert_allclose(matrix, [[1, 3], [np.nan, 4]], equal_nan=True)
    assert ids.tolist() == ["001", "NA"]
    assert labels.tolist() == ["01", "NA"]


def test_histogram_preserves_rare_class_and_predicts_reserved_rows():
    pytest.importorskip("pandas")
    pytest.importorskip("lightgbm")
    train = np.arange(240).reshape(-1, 1).astype(np.float32)
    labels = np.where(train.ravel() < 120, "low", "high")
    labels[-1] = "rare"
    result = classify_histogram(train, labels, np.array([[10.], [200.]]), rounds=12, threads=1)
    assert result["classes"] == ["high", "low", "rare"]
    assert result["training_support"][-1] == 1
    assert result["fit_rows"] + result["validation_rows"] == 240
    assert result["predictions"].tolist() == ["low", "high"]
