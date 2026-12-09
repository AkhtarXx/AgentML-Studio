import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from studio.image import classify_images, load_rgb_zip


def test_image_archive_preserves_requested_order_and_rejects_ambiguous_ids(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    path = tmp_path / "images.zip"
    with ZipFile(path, "w") as archive:
        for folder, name, color in [
            ("one", "01.png", (10, 20, 30)), ("one", "02.png", (20, 30, 40)),
            ("one", "03.png", (40, 50, 60)), ("two", "03.png", (1, 2, 3)),
        ]:
            stream = BytesIO()
            Image.new("RGB", (10, 12), color).save(stream, format="PNG")
            archive.writestr(f"{folder}/{name}", stream.getvalue())
    images = load_rgb_zip(path, ["02.png", "01.png"], size=8)
    assert images.shape == (2, 3, 8, 8)
    assert images[:, :, 0, 0].tolist() == [[20, 30, 40], [10, 20, 30]]
    with pytest.raises(ValueError, match="Ambiguous"):
        load_rgb_zip(path, ["03.png"])


def test_image_selection_uses_only_training_and_exports_multiclass_probabilities():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(13)
    labels = np.repeat(["a", "b", "c"], 12)
    images = rng.integers(0, 16, size=(len(labels), 3, 8, 8), dtype=np.uint8)
    for index in range(3):
        images[index * 12:(index + 1) * 12, index] += 160
    selected = classify_images(images, labels, images[:3], epochs=1, batch_size=8)
    changed = classify_images(images, labels, images[-3:], epochs=1, batch_size=8)
    assert selected["classes"] == ["a", "b", "c"]
    assert selected["validation_scores"] == changed["validation_scores"]
    np.testing.assert_allclose(selected["probabilities"].sum(axis=1), 1)
    assert selected["probabilities"].shape == (3, 3)


def test_image_cli_keeps_csv_ids_and_dispatches_the_metric(tmp_path, monkeypatch):
    from studio import image
    from studio.cli import main

    seen = []

    def read_zip(path, ids, *, size):
        seen.append((str(path), ids, size))
        return np.zeros((len(ids), 3, size, size), dtype=np.uint8)

    def classify(training, labels, prediction, **kwargs):
        assert labels == ["oak", "maple"]
        assert kwargs["metric"] == "roc_auc"
        return {"classes": ["maple", "oak"], "probabilities": np.array([[.25, .75]])}

    monkeypatch.setattr(image, "load_rgb_zip", read_zip)
    monkeypatch.setattr(image, "classify_images", classify)
    train, predict, output = (tmp_path / name for name in ("train.csv", "sample.csv", "result.json"))
    train.write_text("key,label\n001.png,oak\n002.png,maple\n", encoding="utf-8")
    predict.write_text("key\n009.png\n", encoding="utf-8")
    assert main([
        "--root", str(tmp_path / "lake"), "image-train", "--train-labels", str(train),
        "--train-images", "train.zip", "--predict-ids", str(predict), "--predict-images", "test.zip",
        "--id", "key", "--target", "label", "--metric", "roc_auc", "--size", "16", "--output", str(output),
    ]) == 0
    assert seen == [("train.zip", ["001.png", "002.png"], 16), ("test.zip", ["009.png"], 16)]
    assert json.loads(output.read_text())["prediction_ids"] == ["009.png"]
