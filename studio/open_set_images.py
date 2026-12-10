"""Retrieve image identities and calibrate an explicit unknown result."""

import numpy as np


def _normalized(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, np.finfo(np.float32).eps)


def _methods():
    return ("nearest", "centroid", "nearest_centroid", "centered_nearest")


class ImageGallery:
    def __init__(self, embeddings, labels):
        classes, inverse = np.unique(labels, return_inverse=True)
        if not len(classes):
            raise ValueError("At least one known identity is required")
        order = np.argsort(inverse, kind="stable")
        self.classes = classes
        self.embeddings = _normalized(embeddings[order])
        self.starts = np.r_[0, np.flatnonzero(np.diff(inverse[order])) + 1]
        self.centroids = _normalized(np.add.reduceat(self.embeddings, self.starts, axis=0))
        self.mean = self.embeddings.mean(axis=0)
        self.centered = _normalized(self.embeddings - self.mean)

    def rank(self, embeddings, method, *, k=5, batch_size=128):
        """Return up to k distinct known identities in score order."""
        if method not in _methods() or k < 1 or batch_size < 1:
            raise ValueError("Expected a supported retrieval method and positive rank and batch sizes")
        k = min(k, len(self.classes))
        ranks = []
        scores = []
        for position in range(0, len(embeddings), batch_size):
            features = _normalized(embeddings[position:position + batch_size])
            if method == "centroid":
                similarities = features @ self.centroids.T
            elif method == "centered_nearest":
                similarities = np.maximum.reduceat(
                    _normalized(features - self.mean) @ self.centered.T, self.starts, axis=1)
            else:
                similarities = np.maximum.reduceat(features @ self.embeddings.T, self.starts, axis=1)
                if method == "nearest_centroid":
                    similarities = .7 * similarities + .3 * (features @ self.centroids.T)
            order = np.argsort(-similarities, axis=1, kind="stable")[:, :k]
            ranks.append(self.classes[order])
            scores.append(np.take_along_axis(similarities, order, axis=1))
        return np.concatenate(ranks), np.concatenate(scores)


def insert_unknown(identities, similarities, threshold, unknown, k):
    predictions = []
    for names, values in zip(identities, similarities, strict=True):
        rank = int(np.count_nonzero(values > threshold))
        ordered = names.tolist()
        ordered.insert(rank, unknown)
        predictions.append(ordered[:k])
    return predictions


def reciprocal_rank(labels, predictions):
    return np.array([next((1. / rank for rank, label in enumerate(row, 1) if label == target), 0.)
                     for target, row in zip(labels, predictions, strict=True)])


def validation_indices(labels, unknown, seed):
    """Hold out whole identities as unknown and separate photos of known identities."""
    rng = np.random.default_rng(seed)
    classes = np.unique(labels[labels != unknown])
    if len(classes) < 3:
        raise ValueError("Open-set validation requires at least three known identities")
    novel = rng.choice(classes, max(1, round(.12 * len(classes))), replace=False)
    original_unknowns = np.flatnonzero(labels == unknown)
    unknown_validation = rng.permutation(original_unknowns)[:round(.15 * len(original_unknowns))]
    pseudo_unknowns = np.flatnonzero(np.isin(labels, novel))
    gallery = (labels != unknown) & ~np.isin(labels, novel)
    known_validation = []
    for identity in classes[~np.isin(classes, novel)]:
        rows = np.flatnonzero(labels == identity)
        if len(rows) >= 2:
            index = rng.choice(rows)
            known_validation.append(index)
            gallery[index] = False
    return np.flatnonzero(gallery), np.asarray(sorted(known_validation), dtype=int), np.r_[unknown_validation, pseudo_unknowns]


def fit_open_set(training, labels, prediction, *, unknown, seed=42, k=5):
    training, prediction = (np.asarray(matrix, dtype=np.float32) for matrix in (training, prediction))
    labels = np.asarray(labels, dtype=str)
    if (training.ndim != 2 or prediction.ndim != 2 or not len(training) or not len(prediction)
            or not training.shape[1] or prediction.shape[1] != training.shape[1] or labels.shape != (len(training),)
            or not np.isfinite(training).all() or not np.isfinite(prediction).all() or k < 1):
        raise ValueError("Expected aligned labeled embeddings, prediction embeddings and a positive rank limit")
    gallery, known, novel = validation_indices(labels, unknown, seed)
    if not len(known):
        raise ValueError("At least one known identity needs distinct observations for validation")
    valid = np.r_[known, novel]
    targets = np.r_[labels[known], np.full(len(novel), unknown)]
    validation_gallery = ImageGallery(training[gallery], labels[gallery])
    reports = {}
    best = None
    for method in _methods():
        ranked, scores = validation_gallery.rank(training[valid], method, k=k)
        thresholds = np.unique(np.r_[-2., np.quantile(scores, np.linspace(0., 1., 51)), 2.])
        losses = []
        for threshold in thresholds:
            results = insert_unknown(ranked, scores, threshold, unknown, k)
            precision = reciprocal_rank(targets, results)
            losses.append((float(precision.mean()), float(threshold), float(precision[:len(known)].mean()),
                           float(precision[len(known):].mean())))
        accuracy, threshold, known_map, novel_map = max(losses, key=lambda value: value[0])
        reports[method] = {"validation_map_at_k": accuracy, "threshold": threshold,
                           "validation_known_map_at_k": known_map, "validation_unknown_map_at_k": novel_map}
        if best is None or accuracy > best[0]:
            best = (accuracy, method, threshold)
    _, selected, threshold = best
    known_gallery = labels != unknown
    final = ImageGallery(training[known_gallery], labels[known_gallery])
    ranked, scores = final.rank(prediction, selected, k=k)
    return {
        "selected": selected, "threshold": threshold, "candidate_validation": reports,
        "validation_known_images": len(known), "validation_unknown_images": len(novel),
        "gallery_identities": len(final.classes), "gallery_images": int(known_gallery.sum()),
        "predictions": insert_unknown(ranked, scores, threshold, unknown, k),
    }
