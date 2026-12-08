import numpy as np
import pytest

from studio.crystal import crystal_features, predict_crystal_properties


def test_crystal_features_preserve_periodic_geometry_under_rotation_and_reordering():
    ase = pytest.importorskip("ase")
    crystal = ase.Atoms("Ga2O3", positions=[[0, 0, 0], [2.2, 1.4, .3], [.7, 1.9, .4],
                                           [1.5, .2, 2.1], [2.3, 2.1, 1.7]],
                        cell=[[5.2, .2, 0], [0, 5.5, .4], [0, .3, 5.7]], pbc=True)
    moved = crystal[[3, 0, 4, 1, 2]]
    moved.rotate(37, "x", rotate_cell=True)
    moved.translate([7.3, -2.7, 8.9])
    moved.wrap()
    before = crystal_features(crystal)
    after = crystal_features(moved)
    for reference, transformed in zip(before, after, strict=True):
        assert transformed == pytest.approx(reference, abs=1e-10)


def test_crystal_selection_uses_training_targets_only():
    pytest.importorskip("sklearn")
    rows = [{"fraction": n / 16} for n in range(16)]
    labels = np.column_stack((np.arange(16) / 3, np.arange(16) / 7))
    result = predict_crystal_properties({"baseline": rows}, labels,
                                        {"baseline": [{"fraction": .1}, {"fraction": .9}]}, threads=1)
    assert len(result["selected"]) == 2
    assert all(len(values) == 2 for values in result["validation"].values())
    assert result["predictions"].shape == (2, 2)
    assert np.isfinite(result["predictions"]).all()
