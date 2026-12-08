from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from studio.audio import classify_audio_embeddings, group_validation_indices, load_audio_zip, wav_logmel


def wave(freq, rate):
    wavfile = pytest.importorskip("scipy.io.wavfile")
    samples = 0.7 * np.sin(2 * np.pi * freq * np.arange(rate) / rate)
    stream = BytesIO()
    wavfile.write(stream, rate, (samples * 32767).astype(np.int16))
    return stream.getvalue()


def test_logmel_resamples_and_archive_ids_disambiguate_clips(tmp_path):
    raw = wave(440, 22050)
    audio = wav_logmel(BytesIO(raw))
    original_rate = wav_logmel(BytesIO(wave(440, 16000)))
    assert audio.shape == (1, 32, 32)
    assert audio.max() > 0
    assert audio.mean(axis=-1).argmax() == original_rate.mean(axis=-1).argmax()
    archive = tmp_path / "audio.zip"
    with ZipFile(archive, "w") as zf:
        zf.writestr("speech/001.wav", raw)
        zf.writestr("noise/001.wav", wave(950, 16000))
    features = load_audio_zip(archive, ["speech/001.wav", "noise/001.wav"])
    np.testing.assert_array_equal(features[0], audio)
    assert not np.array_equal(features[0], features[1])
    with pytest.raises(ValueError, match="ambiguous"):
        load_audio_zip(archive, ["001.wav"])


def test_audio_validation_has_disjoint_recording_groups():
    pytest.importorskip("sklearn")
    labels = np.tile(["noise", "voice"], 15)
    groups = np.repeat(np.arange(15), 2)
    valid = group_validation_indices(labels, groups)
    fit = np.setdiff1d(np.arange(len(labels)), valid)
    assert set(groups[fit]).isdisjoint(groups[valid])
    assert set(labels[fit]) == set(labels[valid]) == {"noise", "voice"}


def test_frozen_audio_embedding_selection_ignores_prediction_inputs():
    pytest.importorskip("sklearn")
    labels = np.repeat(["music", "voice"], 12)
    training = np.repeat([[1., 0.], [0., 1.]], 12, axis=0)
    valid = [0, 1, 12, 13]
    first = classify_audio_embeddings(training, labels, np.array([[1., .1]]), valid)
    second = classify_audio_embeddings(training, labels, np.array([[.1, 1.]]), valid)
    assert first["validation_accuracy"] == second["validation_accuracy"]
    assert first["classes"] == ["music", "voice"]
    assert first["probabilities"].argmax() == 0
    assert second["probabilities"].argmax() == 1


def test_native_speech_split_rejects_a_speaker_crossing_partitions():
    pytest.importorskip("sklearn")
    from benchmark.kaggle.audio_replay import official_speaker_partitions

    names = [("yes", f"{speaker}_nohash_0.wav") for speaker in ("a", "b", "c")]
    lists = {"validation_list.txt": ["yes/b_nohash_0.wav"], "testing_list.txt": ["yes/c_nohash_0.wav"]}
    train, valid, test, counts = official_speaker_partitions(names, lists)
    assert (train.tolist(), valid.tolist(), test.tolist(), counts) == ([0], [1], [2], [1, 1, 1])
    with pytest.raises(ValueError, match="speaker-disjoint"):
        official_speaker_partitions([*names, ("no", "c_nohash_0.wav")], lists)
