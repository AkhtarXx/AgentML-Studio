import json

import numpy as np
import pytest

from studio.text_multilabel import classify_multilabel


def test_multilabel_selects_without_prediction_documents_and_keeps_overlap():
    pytest.importorskip("sklearn")
    text = ["common", "planet orbit", "ocean wave", "planet orbit ocean wave"] * 20
    labels = [[0, 0], [1, 0], [0, 1], [1, 1]] * 20
    combined = classify_multilabel(text, labels, ["planet orbit ocean wave"], hash_features=512)
    other = classify_multilabel(text, labels, ["common"], hash_features=512)
    assert combined["validation_macro_auc"] == other["validation_macro_auc"]
    assert combined["probabilities"].shape == (1, 2)
    assert np.all(combined["probabilities"] > other["probabilities"])


def test_multilabel_cli_preserves_prediction_and_class_order(tmp_path):
    pytest.importorskip("sklearn")
    from studio.cli import main

    train, test, out = (tmp_path / name for name in ("train.csv", "test.csv", "out.json"))
    examples = ["common,0,0", "planet orbit,1,0", "ocean wave,0,1", "planet ocean,1,1"] * 20
    content = "".join(f"{i},{row}\n" for i, row in enumerate(examples))
    train.write_text("id,message,space,sea\n" + content, encoding="utf-8")
    test.write_text("id,message\n00100,planet orbit\n00101,ocean wave\n", encoding="utf-8")
    assert main([
        "text-multilabel-train", "--train", str(train), "--predict", str(test), "--id", "id",
        "--text-column", "message", "--labels", "space", "sea", "--output", str(out), "--hash-features", "512",
    ]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["prediction_ids"] == ["00100", "00101"]
    assert result["labels"] == ["space", "sea"]
