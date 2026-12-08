import numpy as np
import pytest

from studio.restoration import pixel_rmse, restore_documents


def test_pixel_metric_weights_pixels_and_requires_matching_shapes():
    actual = [np.zeros((8, 8), dtype=np.uint8), np.full((8, 16), 255, dtype=np.uint8)]
    assert pixel_rmse(actual, [np.ones((8, 8)), np.ones((8, 16))]) == pytest.approx((1 / 3) ** .5)
    with pytest.raises(ValueError, match="dimensions"):
        pixel_rmse(actual, [np.ones((8, 8)), np.ones((8, 8))])


def test_restoration_keeps_prediction_shape_and_seals_page_selection():
    pytest.importorskip("scipy")
    pytest.importorskip("torch")
    rng = np.random.default_rng(23)
    clean = [rng.integers(0, 2, (21, 35), dtype=np.uint8) * 255 for _ in range(6)]
    noisy = [(page.astype(np.float32) * .5 + 64).astype(np.uint8) for page in clean]
    first = restore_documents(noisy, clean, [np.zeros((19, 33), dtype=np.uint8)],
                              epochs=1, patches_per_epoch=32)
    second = restore_documents(noisy, clean, [np.full((37, 25), 255, dtype=np.uint8)],
                               epochs=1, patches_per_epoch=32)
    assert first["validation_rmse"] == second["validation_rmse"]
    assert first["pages"][0].shape == (19, 33)
    assert second["pages"][0].shape == (37, 25)
    assert np.isfinite(second["pages"][0]).all()


def test_restoration_cli_allows_same_filename_from_independent_sources(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    from studio.cli import main

    for name, shade in (("noisy", 110), ("clean", 255), ("unseen", 80)):
        folder = tmp_path / name
        folder.mkdir()
        Image.new("L", (13, 9), shade).save(folder / "1.png")

    def identity(noisy, clean, prediction, **kwargs):
        assert next(noisy)[0, 0] == 110
        assert next(clean)[0, 0] == 255
        return {"pages": [page.astype(np.float32) / 255 for page in prediction]}

    monkeypatch.setattr("studio.restoration.restore_documents", identity)
    destination = tmp_path / "restored"
    assert main([
        "document-restore", "--train-noisy", str(tmp_path / "noisy"),
        "--train-clean", str(tmp_path / "clean"), "--predict", str(tmp_path / "unseen"),
        "--output-directory", str(destination),
    ]) == 0
    with Image.open(destination / "1.png") as result:
        assert result.size == (13, 9)
        assert result.getpixel((0, 0)) == 80
