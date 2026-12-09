"""Convert WAV recordings to fixed-size log-mel features and select audio models."""

from functools import lru_cache
from io import BytesIO
from math import gcd
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np

from studio.image import _classify_rasters


@lru_cache(maxsize=16)
def _mel_projection(rate, fft_length, bands):
    def mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    frequencies = np.fft.rfftfreq(fft_length, 1 / rate)
    edges = 700 * (10 ** (np.linspace(mel(40), mel(rate / 2), bands + 2) / 2595) - 1)
    left = (frequencies[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    right = (edges[2:] - frequencies[:, None]) / (edges[2:] - edges[1:-1])
    return np.maximum(0, np.minimum(left, right)).astype(np.float32)


def read_waveform(stream, *, duration=1.0, rate=16_000):
    """Read PCM or float WAV and return a mono waveform at the requested rate."""
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    if not .25 <= duration <= 30 or rate < 2_000:
        raise ValueError("Expected a valid sample rate and clip duration")
    orig_rate, raw = wavfile.read(stream)
    source_count = round(orig_rate * duration)
    raw = raw[:source_count]
    signal = raw.astype(np.float32)
    if np.issubdtype(raw.dtype, np.integer):
        limits = np.iinfo(raw.dtype)
        if limits.min == 0:
            midpoint = (limits.max + 1) / 2
            signal = (signal - midpoint) / midpoint
        else:
            signal /= float(-limits.min)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if not len(signal) or not np.isfinite(signal).all():
        raise ValueError("WAV samples must be present and finite")
    if orig_rate != rate:
        divisor = gcd(orig_rate, rate)
        signal = resample_poly(signal, rate // divisor, orig_rate // divisor)
    length = round(rate * duration)
    return np.pad(np.clip(signal[:length], -1, 1), (0, max(0, length - len(signal))))


def wav_logmel(stream, *, duration=1.0, rate=16_000, bands=32, frames=32):
    """Read a WAV and return a single uint8 log-mel raster."""
    from scipy.fft import rfft

    if not 8 <= bands <= 128 or not 8 <= frames <= 256:
        raise ValueError("Invalid log-mel shape")
    signal = read_waveform(stream, duration=duration, rate=rate)
    window_size, hop = round(.025 * rate), round(.010 * rate)
    fft_length = 1 << (window_size - 1).bit_length()
    windows = np.lib.stride_tricks.sliding_window_view(signal, window_size)[::hop]
    window = np.hanning(window_size).astype(np.float32)
    amplitude = np.abs(rfft(windows * window, n=fft_length, axis=1)) / window.sum()
    power = np.square(amplitude) @ _mel_projection(rate, fft_length, bands)
    db = np.clip(10 * np.log10(np.maximum(power, 1e-9)), -90, 0)
    if len(db) >= frames:
        edges = np.arange(frames + 1) * len(db) // frames
        reduced = np.add.reduceat(db, edges[:-1], axis=0) / np.diff(edges)[:, None]
    else:
        grid = np.linspace(0, len(db) - 1, frames)
        reduced = np.array([np.interp(grid, np.arange(len(db)), col) for col in db.T]).T
    return np.rint((reduced.T + 90) * (255 / 90)).astype(np.uint8)[None, :, :]


def load_audio_zip(path, identifiers, *, duration=1.0, rate=16_000):
    """Decode WAVs by full archive path or unique filename without extracting files."""
    identifiers = list(identifiers)
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("WAV identifiers must be nonempty and unique")
    with ZipFile(path) as archive:
        entries = {}
        basenames = {}
        for entry in archive.infolist():
            if entry.is_dir() or not entry.filename.lower().endswith(".wav"):
                continue
            if entry.filename in entries:
                raise ValueError(f"Duplicate WAV archive path: {entry.filename}")
            entries[entry.filename] = entry
            basenames.setdefault(PurePosixPath(entry.filename).name, []).append(entry)
        features = np.empty((len(identifiers), 1, 32, 32), dtype=np.uint8)
        used_entries = set()
        for index, identifier in enumerate(identifiers):
            match = entries.get(identifier)
            if match is None:
                candidates = basenames.get(identifier, [])
                if len(candidates) != 1:
                    raise ValueError(f"Missing or ambiguous WAV identifier: {identifier}")
                match = candidates[0]
            if match.filename in used_entries:
                raise ValueError(f"Multiple identifiers resolve to the same WAV: {match.filename}")
            used_entries.add(match.filename)
            with archive.open(match) as stream:
                features[index] = wav_logmel(BytesIO(stream.read()), duration=duration, rate=rate)
    return features


def group_validation_indices(labels, groups, seed=42):
    """Choose a class-complete validation fold with no shared source groups."""
    from sklearn.model_selection import StratifiedGroupKFold

    labels, groups = np.asarray(labels), np.asarray(groups)
    if (groups.shape != labels.shape or not len(labels) or
            any(group is None or not str(group).strip() for group in groups)):
        raise ValueError("Each labeled clip requires a group")
    all_labels = set(labels)
    splits = min(5, len(np.unique(groups)))
    if splits < 2:
        raise ValueError("Audio group validation requires at least two source groups")
    splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed)
    for train, valid in splitter.split(np.arange(len(labels)), labels, groups):
        if set(labels[train]) == all_labels and set(labels[valid]) == all_labels:
            return valid
    raise ValueError("Could not form a group-disjoint split with every class on both sides")


def classify_audio(training, labels, prediction, *, seed=42, epochs=5, batch_size=128,
                   validation_indices=None):
    """Compare prior, pooled log-mel and a time–frequency residual network."""
    result = _classify_rasters(
        training, labels, prediction, metric="accuracy", seed=seed, epochs=epochs,
        flip=False, batch_size=batch_size, channels=1, validation_indices=validation_indices,
        pooled_candidate="pooled_logmel_logistic",
    )
    return result


def classify_audio_embeddings(training, labels, prediction, validation_indices):
    """Select a regularized linear head on frozen per-clip embeddings."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.preprocessing import Normalizer
    from sklearn.pipeline import make_pipeline

    training, prediction = np.asarray(training), np.asarray(prediction)
    labels, valid = np.asarray(labels), np.asarray(validation_indices)
    indices = np.arange(len(labels))
    if (training.ndim != 2 or prediction.ndim != 2 or training.shape[1] != prediction.shape[1] or
            len(training) != len(labels) or not len(prediction) or not np.isfinite(training).all() or
            not np.isfinite(prediction).all()):
        raise ValueError("Expected aligned finite audio embeddings of equal width")
    if (valid.ndim != 1 or not np.issubdtype(valid.dtype, np.integer) or not len(valid) or
            valid.min() < 0 or valid.max() >= len(indices) or len(np.unique(valid)) != len(valid)):
        raise ValueError("Validation indices must identify distinct labeled audio rows")
    fit = np.setdiff1d(indices, valid)
    if len(np.unique(labels)) < 2 or set(labels[fit]) != set(labels[valid]):
        raise ValueError("Training and validation must represent all audio classes")

    def linear(strength):
        return make_pipeline(Normalizer(), LogisticRegression(C=strength, max_iter=500))

    scores = {}
    for strength in (.5, 5., 50.):
        candidate = linear(strength).fit(training[fit], labels[fit])
        scores[strength] = float(accuracy_score(labels[valid], candidate.predict(training[valid])))
    selected = max(scores, key=scores.get)
    fitted = linear(selected).fit(training, labels)
    return {
        "classes": fitted.classes_.tolist(), "selected_c": selected,
        "validation_accuracy": {str(key): value for key, value in scores.items()},
        "probabilities": fitted.predict_proba(prediction),
    }
