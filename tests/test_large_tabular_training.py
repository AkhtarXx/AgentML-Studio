import numpy as np
import pytest

from studio.large_tabular import ColumnEncoder, classify_large


def test_fixed_width_tokens_handle_unseen_and_malformed_values():
    pd = pytest.importorskip("pandas")
    train = pd.DataFrame({"token": [f"T{i:04d}" for i in range(300)], "group": ["seen"] * 300,
                          "numeric": np.arange(300, dtype=np.float64)})
    encoder = ColumnEncoder(train)
    predict = pd.DataFrame({"token": ["T9999", "too long", None], "group": ["new", "seen", None],
                            "numeric": [0., np.nan, 2.]})
    plain = encoder.transform(predict, structured=False)
    expanded = encoder.transform(predict, structured=True)
    assert encoder.tokens == {"token": 5}
    assert plain.shape == (3, 2)
    assert expanded.shape == (3, 8)
    assert plain[1].isna().tolist() == [True, False, True]
    assert expanded[7].iloc[0] == 2
    assert expanded[7].iloc[1:].isna().all()


def test_mixed_classifier_seals_validation_from_prediction_values():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    random = np.random.default_rng(18)
    train = pd.DataFrame({"token": [f"T{i:04d}" for i in range(360)], "numeric": random.normal(size=360)})
    labels = (train.numeric > 0).astype(int)
    predict = pd.DataFrame({"token": ["T9999", None], "numeric": [1., -1.]})
    first = classify_large(train, labels, predict, rounds=6, threads=1)
    second = classify_large(train, labels, predict.iloc[::-1], rounds=6, threads=1)
    assert first["validation"] == second["validation"]
    assert "structured_lightgbm" in first["validation"]
    np.testing.assert_allclose(first["probabilities"], second["probabilities"][::-1])
    assert first["probabilities"][0] > first["probabilities"][1]


def test_periodic_classifier_handles_missing_and_unseen_categories():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    train = pd.DataFrame({"category": ["a", "b"] * 12, "amount": [0., 1.] * 12})
    unseen = pd.DataFrame({"category": ["c", None], "amount": [np.nan, 0.]})
    result = classify_large(train, np.arange(24) % 2, unseen, neural_epochs=2, trees=False)
    assert result["selected"] == "periodic_resnet"
    assert len(result["validation"]["periodic_resnet"]["epoch_auc"]) == 2
    assert result["probabilities"].shape == (2,)
    assert np.isfinite(result["probabilities"]).all()
