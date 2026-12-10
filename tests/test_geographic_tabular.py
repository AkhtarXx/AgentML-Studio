import numpy as np
import pytest

from studio.geo_features import coordinate_pair_features, paired_location_frame
from studio.tabular_sampling import sample_csv


def test_csv_sample_is_uniform_over_source_positions_and_chunk_independent(tmp_path):
    pd = pytest.importorskip("pandas")
    path = tmp_path / "observations.csv"
    pd.DataFrame({"row": range(104), "unused": 3}).to_csv(path, index=False)
    first = sample_csv(path, rows=104, sample_size=23, chunksize=7, usecols=["row"])
    second = sample_csv(path, rows=104, sample_size=23, chunksize=43, usecols=["row"])
    pd.testing.assert_frame_equal(first, second)
    expected = np.random.default_rng(42).choice(104, 23, replace=False, shuffle=False)
    np.testing.assert_array_equal(first.row, np.sort(expected))
    with pytest.raises(ValueError, match="Expected 105 CSV rows, read 104"):
        sample_csv(path, rows=105, sample_size=23, chunksize=11)


def test_distances_support_antimeridian_identical_and_missing_coordinates():
    result = coordinate_pair_features([0, 34, 120, np.nan], [179, -118, 25, 0],
                                      [0, 34, 12, 0], [-179, -118, 25, 0])
    np.testing.assert_allclose(result["great_circle_km"][:2], [222.39, 0], atol=.01)
    np.testing.assert_allclose(result["east_west_km"][:2], [222.39, 0], atol=.01)
    assert np.isnan(result["great_circle_km"][2:]).all()


def test_shared_location_fields_preserve_duplicate_source_indices():
    pd = pytest.importorskip("pandas")
    coordinates = pd.DataFrame({
        "origin_north": [0, 0], "origin_east": [0, 0],
        "destination_north": [0, 0], "destination_east": [1, 2],
    }, index=[4, 4])
    dates = pd.Series(pd.to_datetime(["2024-01-04", "2024-03-06"]), index=coordinates.index)
    features, baseline = paired_location_frame(coordinates, dates)
    assert features.index.tolist() == [4, 4]
    assert features.month.tolist() == [1, 3]
    assert baseline[:4] == list(coordinates)
    np.testing.assert_allclose(features.great_circle_km, [111.195, 222.390], atol=.002)


def test_taxi_fields_keep_invalid_rows_and_use_local_pickup_hours():
    pd = pytest.importorskip("pandas")
    from benchmark.kaggle.mle_taxi_fare import fields

    trips = pd.DataFrame({
        "pickup_latitude": [40.7, 0], "pickup_longitude": [-74, 0],
        "dropoff_latitude": [40.7, 40.7], "dropoff_longitude": [-74.01, -74.01],
        "pickup_datetime": ["2012-01-01 03:45:00 UTC", "2012-07-01 03:45:00 UTC"],
        "passenger_count": [1, 2],
    }, index=[7, 5])
    transformed, baseline_fields = fields(trips)
    assert transformed.index.tolist() == [7, 5]
    assert transformed.year.tolist() == [2011, 2012]
    assert transformed.hour.tolist() == [22, 23]
    assert "great_circle_km" not in baseline_fields
    assert transformed.loc[7, "great_circle_km"] == pytest.approx(.843, abs=.002)
    assert np.isnan(transformed.loc[5, "great_circle_km"])
