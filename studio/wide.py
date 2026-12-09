"""Select binary models on wide dense or sparse numeric feature matrices."""

import numpy as np


def classify_wide(train, labels, prediction, *, seed=42):
    """Return positive-class probabilities using fold-local preprocessing and feature selection."""
    from scipy.sparse import issparse
    from sklearn.base import clone
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.dummy import DummyClassifier
    from sklearn.feature_selection import SelectKBest, r_regression
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.utils.validation import check_array

    def matrix(values):
        return check_array(values, accept_sparse="csr", dtype=[np.float32, np.float64],
                           ensure_all_finite="allow-nan")

    train, prediction = matrix(train), matrix(prediction)
    if train.shape[1] != prediction.shape[1] or issparse(train) != issparse(prediction):
        raise ValueError("Training and prediction matrices must have the same width and storage type")
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != train.shape[0]:
        raise ValueError("Expected one label per training row")
    if labels.dtype.kind not in "biufUS" or (labels.dtype.kind == "f" and not np.isfinite(labels).all()):
        raise ValueError("Labels must be finite numbers or strings")
    classes, encoded, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(classes) != 2 or counts.min() < 3:
        raise ValueError("Expected two classes with at least three training rows each")

    def correlation(values, targets):
        return np.abs(r_regression(values, targets, force_finite=True))

    def logistic(c):
        return LogisticRegression(C=c, solver="liblinear", intercept_scaling=10, max_iter=500)

    candidates = {
        "class_prior": DummyClassifier(strategy="prior"),
        "ridge_logistic": logistic(1),
        "strong_ridge_logistic": logistic(.01),
    }
    for width in (128, 1024):
        if width < train.shape[1]:
            candidates[f"correlation_{width}_ridge"] = make_pipeline(SelectKBest(correlation, k=width), logistic(.1))
    if counts.min() >= 5 and train.shape[0] <= 1000 and train.shape[0] * train.shape[1] <= 20_000_000:
        calibration = StratifiedKFold(3, shuffle=True, random_state=seed)
        candidates["rbf_svm"] = CalibratedClassifierCV(SVC(C=4), cv=calibration, ensemble=False)

    def preprocessor():
        return make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(with_mean=False))

    folds = min(5, int(counts.min()))
    fold_scores = {name: [] for name in candidates}
    squared_sums = dict.fromkeys(candidates, 0.0)
    for fit, valid in StratifiedKFold(folds, shuffle=True, random_state=seed).split(train, encoded):
        prep = preprocessor()
        x_fit = prep.fit_transform(train[fit])
        x_valid = prep.transform(train[valid])
        for name, model in candidates.items():
            probabilities = clone(model).fit(x_fit, encoded[fit]).predict_proba(x_valid)[:, 1]
            errors = np.square(probabilities - encoded[valid])
            fold_scores[name].append(float(errors.mean()))
            squared_sums[name] += float(errors.sum())

    losses = {name: total / len(encoded) for name, total in squared_sums.items()}
    selection = min(losses, key=losses.get)
    prep = preprocessor()
    model = candidates[selection].fit(prep.fit_transform(train), encoded)
    predicted = model.predict_proba(prep.transform(prediction))[:, 1]
    return {
        "selected": selection, "classes": classes.tolist(), "features": train.shape[1],
        "storage": "sparse_csr" if issparse(train) else "dense",
        "validation_folds": folds, "validation_brier": losses, "fold_brier": fold_scores,
        "probabilities": predicted,
    }
