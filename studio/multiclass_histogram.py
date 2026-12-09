"""Bounded-memory CSV multiclass classification with histogram trees."""

import numpy as np


def load_numeric_csv(path, features, identifier, target=None, *, id_dtype="string", target_dtype="string"):
    """Read projected columns in chunks and keep the training matrix in float32."""
    import pandas as pd

    source = pd.read_csv(path, nrows=0)
    fields = [*features, identifier]
    if target is not None:
        fields.append(target)
    if not features or len(fields) != len(set(fields)) or not set(fields).issubset(source.columns):
        raise ValueError("Expected distinct declared feature, ID and target columns")
    dtypes = {**dict.fromkeys(features, np.float32), identifier: id_dtype}
    missing = {**dict.fromkeys(features, ["", "NA", "N/A", "NaN", "nan", "NULL", "null"]), identifier: [""]}
    if target is not None:
        dtypes[target] = target_dtype
        missing[target] = [""]
    matrix_parts, ids, labels = [], [], []
    for frame in pd.read_csv(path, usecols=fields, dtype=dtypes, chunksize=100_000,
                             keep_default_na=False, na_values=missing):
        matrix_parts.append(frame[features].to_numpy(dtype=np.float32, copy=False))
        ids.append(frame[identifier].to_numpy())
        if target is not None:
            labels.append(frame[target].to_numpy())
    if not matrix_parts:
        raise ValueError("Expected a nonempty input")
    identifiers = np.concatenate(ids)
    index = pd.Index(identifiers)
    if index.hasnans or not index.is_unique:
        raise ValueError("Expected nonempty input with nonmissing unique IDs")
    return np.concatenate(matrix_parts, axis=0), identifiers, (
        np.concatenate(labels) if target is not None else None
    )


def classify_histogram(train, labels, prediction, *, rounds=180, threads=2, seed=42, on_progress=None):
    """Fit on almost all labeled rows, keeping rare singleton classes in the fit partition."""
    import lightgbm as lgb
    from pandas import isna

    train = np.asarray(train, dtype=np.float32)
    prediction = np.asarray(prediction, dtype=np.float32)
    labels = np.asarray(labels)
    if (rounds < 1 or threads < 1 or train.ndim != 2 or prediction.ndim != 2
            or not train.shape[1] or train.shape[1] != prediction.shape[1] or not len(prediction)
            or labels.ndim != 1 or len(labels) != len(train) or isna(labels).any()
            or (labels.dtype.kind == "f" and not np.isfinite(labels).all())
            or np.isinf(train).any() or np.isinf(prediction).any()):
        raise ValueError("Expected aligned numerical matrices, nonmissing labels and a positive training budget")
    classes, y, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(classes) < 2:
        raise ValueError("At least two classes are required")
    rng = np.random.default_rng(seed)
    # Cap validation memory. Preserve a fit example for every class.
    fraction = min(.20, 72_000 / len(train))
    order = rng.permutation(len(train))
    boundaries = np.maximum(0, np.minimum(counts - 1, np.maximum(1, np.rint(counts * fraction)))).astype(int)
    by_class = order[np.argsort(y[order], kind="stable")]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    valid = np.concatenate([by_class[start:start + size] for start, size in zip(starts, boundaries, strict=True)])
    if not len(valid):
        raise ValueError("At least one class must have multiple examples for validation")
    mask = np.ones(len(train), dtype=bool)
    mask[valid] = False
    objective, metric = ("binary", "binary_error") if len(classes) == 2 else ("multiclass", "multi_error")
    model = lgb.LGBMClassifier(
        objective=objective, metric=metric, n_estimators=rounds, learning_rate=.12,
        num_leaves=96, max_bin=63, min_child_samples=50, reg_lambda=.3,
        data_sample_strategy="goss", top_rate=.2, other_rate=.15,
        n_jobs=threads, random_state=seed, deterministic=True, force_col_wise=True, verbosity=-1,
    )
    callbacks = [lgb.early_stopping(30, first_metric_only=True, verbose=False)]
    if on_progress is not None:
        callbacks.append(on_progress)
    x_valid, y_valid = train[valid], y[valid]
    model.fit(train[mask], y[mask], eval_set=[(x_valid, y_valid)], callbacks=callbacks)
    prior = np.bincount(y[mask], minlength=len(classes)).argmax()
    metrics = {
        "class_prior": float(np.mean(y_valid == prior)),
        "histogram_boosting": 1 - float(model.best_score_["valid_0"][metric]),
    }
    choice = max(metrics, key=metrics.get)
    if choice == "class_prior":
        estimates = np.full(len(prediction), prior, dtype=int)
    else:
        estimates = []
        for part in np.array_split(prediction, (len(prediction) + 99_999) // 100_000):
            scores = model.booster_.predict(part, num_iteration=model.best_iteration_)
            estimates.append((scores > .5).astype(int) if len(classes) == 2 else scores.argmax(axis=1))
        estimates = np.concatenate(estimates)
    return {
        "selected": choice, "classes": classes.tolist(), "training_support": counts.tolist(),
        "fit_rows": int(mask.sum()), "validation_rows": len(valid), "validation_accuracy": metrics,
        "best_iteration": model.best_iteration_, "predictions": classes[estimates],
    }
