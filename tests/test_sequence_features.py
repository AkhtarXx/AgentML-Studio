import numpy as np
import pytest

from studio.sequence_features import OperatingRegimeScaler, causal_history


def test_causal_features_ignore_the_future_and_reset_at_group_boundaries():
    time = [0, .25, .75, 0, .25, .5]
    starts = [True, False, False, True, False, False]
    first = causal_history(time, [5, 7, 11, 2, 3, 4], starts, lags=(1, 2))
    changed = causal_history(time, [1e29, 1e29, 1e29, 2, 3, 90], starts, lags=(1, 2))
    np.testing.assert_allclose(first["integral"], [0, 1.5, 6, 0, .625, 1.5])
    for field in first:
        np.testing.assert_array_equal(first[field][3:5], changed[field][3:5])
    np.testing.assert_allclose(first["lag_1"], [np.nan, 5, 7, np.nan, 2, 3], equal_nan=True)
    np.testing.assert_allclose(first["lag_2"], [np.nan, np.nan, 5, np.nan, np.nan, 2], equal_nan=True)


def test_integration_counts_only_intervals_with_two_observed_endpoints():
    fields = causal_history([0, 1, 2, 5], [2, np.nan, 6, 8], [True, False, False, False])
    np.testing.assert_array_equal(fields["integral"], [0, 0, 0, 21])
    np.testing.assert_array_equal(fields["integrated_duration"], [0, 0, 0, 3])
    with pytest.raises(ValueError, match="nondecreasing"):
        causal_history([0, 2, 1], [1, 2, 3], [True, False, False])


def test_regime_normalization_uses_frozen_training_statistics():
    pytest.importorskip("sklearn")
    scaler = OperatingRegimeScaler([[0], [0], [10], [10]], [[1, 1], [3, 1], [11, 7], [15, 7]], regimes=2)
    before = scaler.transform([[10], [0]], [[15, 8], [1, 0]])
    extended = scaler.transform([[10], [0], [10]], [[15, 8], [1, 0], [1e12, np.nan]])
    np.testing.assert_array_equal(before, [[1, 1], [-1, -1]])
    np.testing.assert_array_equal(before, extended[:2])
    assert np.isnan(extended[-1, -1])


def test_ventilator_replay_uses_available_inputs_and_keeps_complete_breaths():
    pd = pytest.importorskip("pandas")
    from benchmark.kaggle.mle_ventilator import breath_blocks, features

    frame = pd.DataFrame({
        "breath_id": np.repeat([34, 99], 80), "R": 20, "C": 50, "u_out": 0,
        "time_step": np.tile(np.arange(80) / 10, 2), "u_in": 4, "pressure": np.arange(160),
    })
    starts, keys = breath_blocks(frame)
    assert keys.tolist() == [34, 99]
    np.testing.assert_array_equal(np.flatnonzero(starts), [0, 80])
    transformed = features(frame, starts, "causal_history")
    assert "pressure" not in transformed and "breath_id" not in transformed
    assert transformed.loc[80, "integral"] == 0
    assert np.isnan(transformed.loc[80, "lag_1"])
    with pytest.raises(ValueError, match="80 rows"):
        breath_blocks(frame.iloc[:-1])
