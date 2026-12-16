"""Train-fitted encoders: correctness, no target leakage, persistence."""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
sklearn = pytest.importorskip("sklearn")

from studio import Encoder  # noqa: E402
from studio.encoding import _target_map  # noqa: E402


def test_target_map_matches_scikit_learn_smooth_auto() -> None:
    from sklearn.preprocessing import TargetEncoder

    X = np.array([["dog"] * 20 + ["cat"] * 30 + ["snake"] * 38], dtype=object).T
    y = np.array([90.3] * 5 + [80.1] * 15 + [20.4] * 5 + [20.1] * 25 + [21.2] * 8 + [49] * 30)
    sk = TargetEncoder(smooth="auto", target_type="continuous").fit(X, y)
    ours = _target_map(pd.Series(X[:, 0]).astype("string"), y)["levels"]
    for level, value in zip(sk.categories_[0], sk.encodings_[0]):
        assert ours[level] == pytest.approx(value)


def test_out_of_fold_encoding_does_not_invent_signal_from_noise() -> None:
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    n = 4000
    train = pd.DataFrame({"noise_id": rng.integers(0, 1500, n).astype(str),  # many tiny levels, no signal
                          "y": (rng.random(n) < 0.3).astype(int)})
    enc = Encoder(target="y")
    oof = enc.fit_transform(train)["noise_id_te"]
    naive = enc.transform(train)["noise_id_te"]  # in-sample map: what a careless encoder does
    assert roc_auc_score(train.y, naive) > 0.7          # in-sample encoding memorises the labels
    assert abs(roc_auc_score(train.y, oof) - 0.5) < 0.05  # out-of-fold stays at chance


def test_count_encoding_of_noise_carries_no_target_signal() -> None:
    """Wave 12 C (R2 §7 build #1's planted-noise extension): the count map is
    target-free by construction — random-column counts must not move AUC, the
    same law the OOF-TE column obeys."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(1)
    n = 4000
    train = pd.DataFrame({"noise_id": rng.integers(0, 1500, n).astype(str),
                          "y": (rng.random(n) < 0.3).astype(int)})
    enc = Encoder(target="y")
    out = enc.fit_transform(train)
    assert abs(roc_auc_score(train.y, out["noise_id_count"]) - 0.5) < 0.05


def test_shared_oof_core_is_pandas_free_and_replay_exact() -> None:
    """Wave 12 C: the shared OOF core (the Encoder, the target_encode action
    and the trainer's TE arm all import it) needs no pandas and reproduces
    the same values for the same seed — the replay contract."""
    from studio.encoding import out_of_fold_target_encode

    rng = np.random.default_rng(2)
    keys = [str(value) for value in rng.integers(0, 40, 300)]
    y = rng.random(300)
    first = out_of_fold_target_encode(keys, y, folds=5, seed=3)
    second = out_of_fold_target_encode(keys, y, folds=5, seed=3)
    assert list(first) == list(second)
    other = out_of_fold_target_encode(keys, y, folds=5, seed=4)
    assert not np.allclose(first, other)


def test_counts_rare_missing_group_relative_unseen_and_persistence(tmp_path) -> None:
    train = pd.DataFrame({"city": ["a"] * 60 + ["b"] * 39 + ["z"],
                          "merchant": ["m1", "m2"] * 50,
                          "amount": [10.0, 30.0] * 50,
                          "tip": [None] * 10 + [1.0] * 90,
                          "y": [0, 1] * 50})
    test = pd.DataFrame({"city": ["a", "new"], "merchant": ["m1", "m9"], "amount": [20.0, 5.0],
                         "tip": [None, 2.0], "y": [0, 1]})
    enc = Encoder(target="y", group_by=["merchant"], values=["amount"], rare_min=0.05)
    enc.fit_transform(train)
    out = enc.transform(test)
    assert out["city_count"].tolist() == [60.0, 0.0]
    assert out["city_grouped"].tolist() == ["a", "__rare__"]      # unseen -> rare bucket
    assert out["city_te"].iloc[1] == pytest.approx(0.5)            # unseen -> prior
    assert out["tip_missing"].tolist() == [1, 0]
    assert out["amount_minus_merchant_mean"].iloc[0] == pytest.approx(10.0)
    assert np.isnan(out["amount_merchant_mean"].iloc[1])           # unseen group
    loaded = Encoder.load(enc.save(tmp_path / "enc.json"))
    pd.testing.assert_frame_equal(loaded.transform(test), out)
    assert set(enc.new_columns) <= set(out.columns)
    with pytest.raises(ValueError, match="fit"):
        Encoder().transform(test)
