"""Extract reusable visual features from a frozen EfficientNet."""

from itertools import islice

import numpy as np


def encode_images(paths, *, batch_size=32, channels_last=False):
    """Embed images in input order without keeping all decoded pixels in RAM."""
    if batch_size < 1:
        raise ValueError("Image batch size must be positive")

    try:
        import torch
        from PIL import Image, ImageOps
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "PIL", "torchvision"}:
            raise
        raise ValueError("EfficientNet requires the AgentML Studio image-transfer extra") from exc

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = efficientnet_b0(weights=weights).eval().to(device)
    memory_format = torch.channels_last if channels_last else torch.contiguous_format
    if channels_last:
        model = model.to(memory_format=memory_format)
    transform = weights.transforms()
    source = iter(paths)
    features = []
    with torch.inference_mode():
        while True:
            images = []
            for path in islice(source, batch_size):
                with Image.open(path) as image:
                    images.append(transform(ImageOps.exif_transpose(image).convert("RGB")))
            if not images:
                break
            inputs = torch.stack(images).to(device=device, memory_format=memory_format)
            activations = model.features(inputs)
            features.append(model.avgpool(activations).flatten(1).cpu().numpy())
    if not features:
        raise ValueError("Expected at least one image")
    return np.concatenate(features), weights.name, str(device)


def classify_embeddings(training, labels, prediction, *, seed=42):
    """Compare calibrated image heads with only labeled training embeddings."""
    from scipy.optimize import minimize_scalar
    from scipy.special import softmax
    from sklearn.linear_model import Ridge
    from sklearn.metrics import log_loss
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import normalize

    train, test = (np.asarray(matrix, dtype=np.float32) for matrix in (training, prediction))
    labels = np.asarray(labels)
    if (train.ndim != 2 or test.ndim != 2 or not train.shape[1] or train.shape[1] != test.shape[1]
            or not len(test) or labels.ndim != 1 or len(labels) != len(train)
            or not np.isfinite(train).all() or not np.isfinite(test).all()):
        raise ValueError("Expected aligned finite image embeddings")
    if labels.dtype.kind not in "biufUS" and not all(isinstance(label, str) and label for label in labels):
        raise ValueError("Expected homogeneous numeric or string labels")
    if labels.dtype.kind == "f" and not np.isfinite(labels).all():
        raise ValueError("Numeric labels must be finite")
    classes, targets, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(classes) < 2 or counts.min() < 2:
        raise ValueError("Each image class must have at least two labeled examples")
    fit, valid = train_test_split(np.arange(len(train)), test_size=max(len(classes), round(len(train) * .2)),
                                  stratify=targets, random_state=seed)
    if len(np.unique(targets[fit])) != len(classes) or len(np.unique(targets[valid])) != len(classes):
        raise ValueError("Every class must appear in fit and validation")
    class_indices = np.arange(len(classes))
    train, test = normalize(train), normalize(test)

    def logits(method, fit_matrix, fit_targets, inference):
        indicators = (fit_targets[:, None] == class_indices).astype(np.float32)
        if method == "centroid":
            centers = normalize(indicators.T @ fit_matrix)
            return inference @ centers.T
        return Ridge(alpha=method).fit(fit_matrix, indicators).predict(inference)

    candidates = {"centroid": "centroid", "ridge_0.01": .01, "ridge_0.1": .1, "ridge_1": 1.}
    prior = np.bincount(targets[fit], minlength=len(classes)) / len(fit)
    scores = {"class_prior": float(log_loss(targets[valid], np.tile(prior, (len(valid), 1)), labels=class_indices))}
    scales = {}
    for name, method in candidates.items():
        estimate = logits(method, train[fit], targets[fit], train[valid]).astype(np.float64)

        def loss(log_scale):
            probabilities = softmax(np.exp(log_scale) * estimate, axis=1)
            return float(log_loss(targets[valid], probabilities, labels=class_indices))
        search = minimize_scalar(loss, bounds=(-2, 5), method="bounded")
        scores[name], scales[name] = float(search.fun), float(np.exp(search.x))
    selected = min(scores, key=scores.get)
    if selected == "class_prior":
        probabilities = np.tile(counts / len(train), (len(test), 1))
    else:
        estimate = logits(candidates[selected], train, targets, test).astype(np.float64)
        probabilities = softmax(scales[selected] * estimate, axis=1)
    return {"selected": selected, "classes": classes.tolist(), "validation_rows": len(valid),
            "validation_log_loss": scores, "logit_scales": scales, "probabilities": probabilities}
