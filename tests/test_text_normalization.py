import csv
import json

import pytest

from studio.text_normalization import TokenNormalizer, read_sentences, rules


def test_streaming_sentence_validation_and_context(tmp_path, capsys):
    from studio.cli import main

    training = tmp_path / "train.csv"
    with training.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sentence_id", "token_id", "before", "after", "class"])
        for sentence in range(21):
            previous, spoken = ("page", "one") if sentence % 2 == 0 else ("year", "first")
            writer.writerow([sentence, 0, previous, previous, "PLAIN"])
            writer.writerow([sentence, 1, "I", spoken, "ROMAN"])
    normalizer = TokenNormalizer("en")
    report = normalizer.fit(training)
    assert report["training_tokens"] == 38
    assert report["validation_sentences"] == 2
    assert normalizer.predict_sentence(["page", "I"]) == ["page", "one"]
    assert normalizer.predict_sentence(["year", "I"]) == ["year", "first"]
    prediction, result = tmp_path / "prediction.csv", tmp_path / "spoken.jsonl"
    prediction.write_text("sentence_id,token_id,before\n5,0,year\n5,1,I\n", encoding="utf-8")
    assert main([
        "normalize-text", "--train", str(training), "--predict", str(prediction),
        "--language", "en", "--output", str(result), "--json",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["prediction_rows"] == 2
    assert json.loads(result.read_text(encoding="utf-8").splitlines()[1]) == {"id": "5_1", "after": "first"}


def test_normalization_keeps_periods_and_rejects_missing_token_order(tmp_path):
    path = tmp_path / "tokens.csv"
    path.write_text("sentence_id,token_id,before\n0,1,.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous token IDs"):
        list(read_sentences(path))
    assert rules(".", "ru") == "."


def test_numeric_rules_are_language_specific():
    pytest.importorskip("num2words")
    assert rules("2021", "en", "in") == "twenty twenty one"
    assert rules("003", "en") == "zero zero three"
    assert rules("4th", "en") == "fourth"
    assert rules("42", "ru") == "сорок два"


def test_templates_generalize_without_replacing_fixed_units():
    pytest.importorskip("num2words")
    from studio.normalization_templates import NumericTemplates

    model = NumericTemplates("en")
    model.fit({
        "7 kg": "seven kilograms", "8 kg": "eight kilograms",
        "9 kg": "nine kilograms", "3 kg": "three kilograms",
        "2 km": "two kilometers",
    })
    assert model.predict("51 kg") == "fifty one kilograms"
    assert model.predict("51 km") is None
    assert model.predict("51kg") is None


def test_templates_learn_more_than_one_written_number():
    pytest.importorskip("num2words")
    from studio.normalization_templates import NumericTemplates

    model = NumericTemplates("en")
    model.fit({
        "10:23": "ten twenty three", "11:28": "eleven twenty eight",
        "12:31": "twelve thirty one", "13:54": "thirteen fifty four",
    })
    assert model.predict("15:49") == "fifteen forty nine"
