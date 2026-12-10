"""Image classification with a validation-selected color or residual model."""

from contextlib import closing
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np


def load_rgb_zip(path, identifiers, *, size=32):
    """Decode images by unique basename without extracting archive members."""
    try:
        from PIL import Image
    except ModuleNotFoundError as exc:
        if exc.name != "PIL":
            raise
        raise ValueError("Image loading requires the AgentML Studio image extra") from exc

    if not 8 <= size <= 256:
        raise ValueError("Image size must be 8–256")
    identifiers = list(identifiers)
    images = np.empty((len(identifiers), 3, size, size), dtype=np.uint8)
    with closing(iter_zip_images(path, identifiers)) as streams:
        for index, stream in enumerate(streams):
            with Image.open(stream) as image:
                resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                images[index] = np.asarray(resized).transpose(2, 0, 1)
    return images


def iter_zip_images(path, identifiers):
    """Yield open image streams in the requested order."""
    identifiers = list(identifiers)
    requested = set(identifiers)
    if len(identifiers) != len(requested):
        raise ValueError("Image IDs must be unique")
    with ZipFile(path) as archive:
        members = {}
        for entry in archive.infolist():
            basename = PurePosixPath(entry.filename).name
            if entry.is_dir() or basename not in requested:
                continue
            if basename in members:
                raise ValueError(f"Ambiguous image filename in archive: {basename}")
            members[basename] = entry
        if set(members) != requested:
            raise ValueError(f"Image archive is missing {len(requested - members.keys())} requested IDs")
        for identifier in identifiers:
            with archive.open(members[identifier]) as stream:
                yield stream


def _small_resnet(nn, classes, channels=3):
    class Residual(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
            )

        def forward(self, image):
            return (image + self.layers(image)).relu()

    layers = []
    widths = (channels, 16, 24, 32) if channels == 1 else (channels, 24, 48, 64)
    for channels_in, channels_out in zip(widths, widths[1:]):
        layers.extend([
            nn.Conv2d(channels_in, channels_out, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channels_out), nn.ReLU(), Residual(channels_out),
        ])
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(widths[-1], classes))


def classify_images(training, labels, prediction, *, metric="log_loss", seed=42, epochs=5,
                    flip=False, batch_size=128):
    """Validate candidates on labeled images, refit the choice and return class probabilities."""
    return _classify_rasters(
        training, labels, prediction, metric=metric, seed=seed, epochs=epochs, flip=flip,
        batch_size=batch_size, channels=3, validation_indices=None, pooled_candidate="spatial_color_logistic",
    )


def _classify_rasters(training, labels, prediction, *, metric, seed, epochs, flip, batch_size,
                      channels, validation_indices, pooled_candidate):
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
        from sklearn.model_selection import train_test_split
        import torch
        from torch import nn
        from torch.nn import functional as fn
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "sklearn"}:
            raise
        raise ValueError("Raster classification requires PyTorch and scikit-learn") from exc

    training, prediction = np.asarray(training), np.asarray(prediction)
    if (training.ndim != 4 or training.shape[1] != channels or training.shape[2] < 8 or training.shape[3] < 8 or
            training.shape[1:] != prediction.shape[1:] or training.dtype != np.uint8 or
            prediction.dtype != np.uint8 or not len(prediction) or len(labels) != len(training)):
        raise ValueError("Expected aligned labels and nonempty, same-sized uint8 raster batches in NCHW order")
    if metric not in {"accuracy", "log_loss", "roc_auc"} or epochs < 1 or batch_size < 2:
        raise ValueError("Choose accuracy, log_loss or roc_auc, at least one epoch and a batch size of at least two")
    classes, targets, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(classes) < 2 or counts.min() < 2:
        raise ValueError("At least two classes with two images each are required")
    indices = np.arange(len(training))
    if validation_indices is None:
        fit, valid = train_test_split(
            indices, test_size=max(len(classes), round(len(indices) * .2)), random_state=seed, stratify=targets
        )
    else:
        valid = np.asarray(validation_indices)
        if (valid.ndim != 1 or not np.issubdtype(valid.dtype, np.integer) or not len(valid) or
                valid.min() < 0 or valid.max() >= len(indices) or len(np.unique(valid)) != len(valid)):
            raise ValueError("Validation indices must identify distinct training rows")
        fit = np.setdiff1d(indices, valid)
    class_indices = np.arange(len(classes))
    if set(targets[fit]) != set(class_indices) or set(targets[valid]) != set(class_indices):
        raise ValueError("Validation and training must each represent all classes")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, unlabeled = torch.from_numpy(training), torch.from_numpy(prediction)
    label_tensor = torch.tensor(targets, dtype=torch.long)

    def score(probabilities):
        if metric == "accuracy":
            return float(accuracy_score(targets[valid], probabilities.argmax(axis=1)))
        if metric == "log_loss":
            return float(log_loss(targets[valid], probabilities, labels=class_indices))
        if len(classes) == 2:
            return float(roc_auc_score(targets[valid], probabilities[:, 1]))
        return float(roc_auc_score(targets[valid], probabilities, multi_class="ovr", labels=class_indices))

    def better(a, b):
        return a < b if metric == "log_loss" else a > b

    def pooled_features(tensor):
        # Pool in batches so the dense float conversion is bounded by the batch size.
        return np.concatenate([
            fn.adaptive_avg_pool2d(batch.float() / 255, (4, 4)).flatten(1).numpy()
            for batch in tensor.split(batch_size)
        ])

    def pixel_batch(batch):
        return batch.to(device=device, dtype=torch.float32) / 127.5 - 1

    def infer(model, tensor):
        model.eval()
        with torch.inference_mode():
            probabilities = np.concatenate([
                model(pixel_batch(batch)).softmax(dim=1).cpu().numpy()
                for batch in tensor.split(batch_size)
            ]).astype(float)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def train_resnet(indices_to_fit, rounds):
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        model = _small_resnet(nn, len(classes), channels).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
        for _ in range(rounds):
            model.train()
            order = indices_to_fit[torch.randperm(len(indices_to_fit), generator=generator).numpy()]
            batches = min((len(order) + batch_size - 1) // batch_size, len(order) // 2)
            for ids in np.array_split(order, max(1, batches)):
                batch = pixel_batch(images[ids])
                if flip:
                    mask = torch.rand(len(ids), generator=generator).to(device) < .5
                    batch = torch.where(mask[:, None, None, None], batch.flip(-1), batch)
                optimizer.zero_grad(set_to_none=True)
                loss = fn.cross_entropy(model(batch), label_tensor[ids].to(device))
                loss.backward()
                optimizer.step()
            yield model

    prior = np.bincount(targets[fit], minlength=len(classes)) / len(fit)
    pooled = pooled_features(images)
    linear = LogisticRegression(max_iter=200)
    linear.fit(pooled[fit], targets[fit])
    trials = {
        "class_prior": score(np.tile(prior, (len(valid), 1))),
        pooled_candidate: score(linear.predict_proba(pooled[valid])),
    }
    best_epoch, best_score = 0, None
    validation_images = images[valid]
    for epoch, model in enumerate(train_resnet(fit, epochs), start=1):
        value = score(infer(model, validation_images))
        if best_score is None or better(value, best_score):
            best_epoch, best_score = epoch, value
    trials["small_resnet"] = best_score
    selected = (min if metric == "log_loss" else max)(trials, key=trials.get)
    if selected == "small_resnet":
        for model in train_resnet(indices, best_epoch):
            pass
        probabilities = infer(model, unlabeled)
    elif selected == pooled_candidate:
        probabilities = linear.fit(pooled, targets).predict_proba(pooled_features(unlabeled))
    else:
        probabilities = np.tile(counts / len(targets), (len(prediction), 1))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return {
        "classes": classes.tolist(), "selected": selected, "selection_metric": metric,
        "validation_rows": len(valid), "validation_scores": trials, "resnet_best_epoch": best_epoch,
        "device": str(device), "probabilities": probabilities,
    }
