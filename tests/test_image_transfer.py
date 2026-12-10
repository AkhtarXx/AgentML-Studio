import json
from zipfile import ZipFile

import numpy as np
import pytest

from studio.image_transfer import classify_embeddings


def test_embedding_selection_uses_training_only_and_returns_class_probabilities():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(2)
    labels = np.repeat(["film", "photo", "scan"], 20)
    centers = np.eye(3, dtype=np.float32)
    training = np.repeat(centers, 20, axis=0) + rng.normal(0, .02, size=(60, 3))
    first = classify_embeddings(training, labels, centers)
    second = classify_embeddings(training, labels, centers[::-1])
    assert first["classes"] == ["film", "photo", "scan"]
    assert first["validation_log_loss"] == second["validation_log_loss"]
    np.testing.assert_allclose(first["probabilities"], second["probabilities"][::-1])
    np.testing.assert_allclose(first["probabilities"].sum(axis=1), 1)
    assert first["probabilities"].argmax(axis=1).tolist() == [0, 1, 2]


def test_transfer_cli_streams_zip_members_and_preserves_prediction_order(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    from studio import image_transfer
    from studio.cli import main

    train_zip, predict_zip = (tmp_path / name for name in ("train.zip", "predict.zip"))
    train_csv, predict_csv, result = (tmp_path / name for name in ("train.csv", "predict.csv", "result.json"))
    labels = {f"{index:02}.jpg": f"class{index % 2}" for index in range(12)}
    train_csv.write_text("file,label\n" + "".join(f"{key},{label}\n" for key, label in labels.items()))
    predict_csv.write_text("file\n99.jpg\n98.jpg\n")
    for path, members in ((train_zip, list(labels)), (predict_zip, ["98.jpg", "99.jpg"])):
        with ZipFile(path, "w") as archive:
            for name in members:
                archive.writestr(f"photos/{name}", name)

    def encode(streams):
        keys = [stream.read().decode() for stream in streams]
        assert keys == [*labels, "99.jpg", "98.jpg"]
        return np.eye(2)[[int(key[:2]) % 2 for key in keys]], "IMAGENET1K_V1", "cpu"

    monkeypatch.setattr(image_transfer, "encode_images", encode)
    assert main([
        "--root", str(tmp_path / "lake"), "image-train", "--encoder", "efficientnet-b0",
        "--train-labels", str(train_csv), "--train-images", str(train_zip),
        "--predict-ids", str(predict_csv), "--predict-images", str(predict_zip),
        "--id", "file", "--target", "label", "--output", str(result),
    ]) == 0
    report = json.loads(result.read_text())
    assert report["encoder"] == "efficientnet-b0"
    assert report["prediction_ids"] == ["99.jpg", "98.jpg"]
    assert np.asarray(report["probabilities"]).argmax(axis=1).tolist() == [1, 0]
