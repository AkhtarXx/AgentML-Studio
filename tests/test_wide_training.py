import json

import numpy as np
import pytest

from studio.wide import classify_wide


@pytest.mark.parametrize("sparse_input", [False, True])
def test_wide_selection_is_independent_of_prediction_data(sparse_input):
    pytest.importorskip("sklearn", minversion="1.6")
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(3)
    train = rng.integers(0, 2, size=(24, 150)).astype(np.float32)
    labels = np.where(train[:, 0] > 0, "z", "a")
    train[0, 1] = np.nan
    prediction = rng.integers(0, 2, size=(5, 150)).astype(np.float32)
    transform = csr_matrix if sparse_input else np.asarray
    first = classify_wide(transform(train), labels, transform(prediction))
    second = classify_wide(transform(train), labels, transform(prediction[::-1]))
    assert first["classes"] == ["a", "z"]
    assert first["validation_brier"] == second["validation_brier"]
    assert "correlation_128_ridge" in first["validation_brier"]
    assert first["storage"] == ("sparse_csr" if sparse_input else "dense")
    np.testing.assert_allclose(first["probabilities"], second["probabilities"][::-1])


def test_wide_cli_accepts_sparse_files_and_serializes_probabilities(tmp_path):
    pytest.importorskip("sklearn", minversion="1.6")
    from scipy.sparse import csr_matrix, save_npz
    from studio.cli import main

    train, labels, prediction, output = (tmp_path / name for name in ("a.npz", "y.npy", "b.npz", "results.json"))
    save_npz(train, csr_matrix(np.eye(12, dtype=np.float32)))
    np.save(labels, np.arange(12) % 2)
    save_npz(prediction, csr_matrix(np.eye(12, dtype=np.float32)[:2]))
    assert main([
        "wide-train", "--train", str(train), "--labels", str(labels), "--predict", str(prediction),
        "--output", str(output),
    ]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["storage"] == "sparse_csr"
    assert len(report["probabilities"]) == 2
    assert all(0 <= value <= 1 for value in report["probabilities"])
