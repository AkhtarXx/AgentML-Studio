"""Validation-based selection for multiclass numeric tables."""

from collections import Counter

import numpy as np


def classify_numeric(train, labels, prediction, *, seed=42):
    """Impute and scale within the fit partition, then refit the chosen classifier."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train, prediction = np.asarray(train, dtype=float), np.asarray(prediction, dtype=float)
    labels = np.asarray(labels)
    if (train.ndim != 2 or prediction.ndim != 2 or labels.ndim != 1 or not train.shape[1] or
            train.shape[1] != prediction.shape[1] or not len(prediction) or len(train) != len(labels) or
            np.isinf(train).any() or np.isinf(prediction).any()):
        raise ValueError("Expected aligned labels and numeric matrices of equal feature width")
    counts = Counter(labels)
    classes = sorted(counts)
    if len(classes) < 2 or min(counts.values()) < 2:
        raise ValueError("Multiclass training requires two or more labeled classes with at least two examples each")
    fit, valid = train_test_split(
        np.arange(len(labels)), stratify=labels, random_state=seed,
        test_size=max(len(classes), round(len(labels) * .2)),
    )
    if set(labels[fit]) != set(classes) or set(labels[valid]) != set(classes):
        raise ValueError("The fit and validation partitions must cover every class")

    def preprocessor():
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())

    # A fixed uniform floor keeps sparse neighbor votes usable for log loss.
    def probabilities(model, values):
        return .995 * model.predict_proba(values) + .005 / len(classes)

    candidates = {
        f"logistic_c{c:g}": (lambda c=c: LogisticRegression(C=c, max_iter=600))
        for c in (.1, 1., 10., 100.)
    }
    if train.shape[1] <= 512:
        candidates.update({
            f"shrinkage_lda_{shrinkage}": (
                lambda shrinkage=shrinkage: LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage)
            ) for shrinkage in ("auto", .15, .5)
        })
    if len(fit) <= 5000:
        for neighbors in (3, 9):
            if len(fit) >= neighbors:
                candidates[f"weighted_neighbors_{neighbors}"] = (
                    lambda neighbors=neighbors: KNeighborsClassifier(n_neighbors=neighbors, weights="distance")
                )
    prep = preprocessor().fit(train[fit])
    x_fit, x_valid = prep.transform(train[fit]), prep.transform(train[valid])
    priors = Counter(labels[fit])
    baseline = np.array([priors[label] / len(fit) for label in classes])
    losses = {"class_prior": float(log_loss(labels[valid], np.tile(baseline, (len(valid), 1)), labels=classes))}
    for name, factory in candidates.items():
        candidate = factory().fit(x_fit, labels[fit])
        losses[name] = float(log_loss(labels[valid], probabilities(candidate, x_valid), labels=classes))
    selected = min(losses, key=losses.get)
    if selected == "class_prior":
        predicted = np.tile([counts[label] / len(labels) for label in classes], (len(prediction), 1))
    else:
        prep = preprocessor().fit(train)
        model = candidates[selected]().fit(prep.transform(train), labels)
        predicted = probabilities(model, prep.transform(prediction))
    return {"selected": selected, "classes": np.asarray(classes).tolist(), "validation_rows": len(valid),
            "validation_log_loss": losses, "probabilities": predicted}
