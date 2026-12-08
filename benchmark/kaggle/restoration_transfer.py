"""Test Kaggle-trained document restoration on the untouched H-DIBCO 2018 corpus."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from benchmark.kaggle.mle_restoration import digest, load_pages
from studio.restoration import pixel_rmse, restore_documents


def read_bmps(path, suffix=""):
    pages = {}
    with ZipFile(path) as archive:
        for member in archive.namelist():
            name = Path(member)
            if name.suffix.lower() != ".bmp":
                continue
            page = name.stem.removesuffix(suffix) if suffix else name.stem
            if page in pages or (suffix and not name.stem.endswith(suffix)):
                raise ValueError(f"Unexpected document archive member: {member}")
            with Image.open(io.BytesIO(archive.read(member))) as image:
                pages[page] = np.array(image.convert("L"))
    return pages


def score(targets, predictions):
    true_positive = false_positive = false_negative = 0
    for actual, estimate in zip(targets, predictions, strict=True):
        foreground, detected = actual < 128, estimate < .5
        true_positive += int(np.count_nonzero(foreground & detected))
        false_positive += int(np.count_nonzero(~foreground & detected))
        false_negative += int(np.count_nonzero(foreground & ~detected))
    return {
        "pixel_rmse": pixel_rmse(targets, predictions),
        "foreground_micro_f1": 2 * true_positive / (2 * true_positive + false_positive + false_negative),
    }


def replay(noisy_path, clean_path, scans_path, targets_path):
    noisy, clean = load_pages(noisy_path), load_pages(clean_path)
    if len(noisy) != 144 or noisy.keys() != clean.keys():
        raise ValueError("Expected the 144 Kaggle document pairs")
    train, _ = train_test_split(sorted(noisy), test_size=.2, random_state=0)
    scans = read_bmps(scans_path)
    if len(scans) != 10:
        raise ValueError("Expected ten H-DIBCO 2018 pages")
    restored = restore_documents(
        (noisy[name] for name in train), (clean[name] for name in train), scans.values(),
    )
    targets = read_bmps(targets_path, "_gt")
    if scans.keys() != targets.keys() or any(
        targets[name].shape != scans[name].shape or not np.isin(targets[name], (0, 255)).all() for name in scans
    ):
        raise ValueError("Expected an aligned binary target for every scanned page")
    truth = [targets[name] for name in scans]
    return {
        "training_dataset": "Denoising Dirty Documents, MLE-bench public split",
        "test_dataset": "H-DIBCO 2018, complete ten-page benchmark",
        "training_pages": len(train),
        "test_pages": len(scans),
        "test_pixels": sum(page.size for page in truth),
        "input_sha256": {path.name: digest(path) for path in (noisy_path, clean_path, scans_path, targets_path)},
        "binarization_threshold": .5,
        "restored": score(truth, restored.pop("pages")),
        "identity": score(truth, [image.astype(np.float32) / 255 for image in scans.values()]),
        **restored,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("noisy", "clean", "scans", "targets"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.noisy, args.clean, args.scans, args.targets), indent=2, allow_nan=False))
