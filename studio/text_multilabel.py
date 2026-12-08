"""Sparse hashed-word and character classification for independent text labels."""

import numpy as np


def classify_multilabel(training, labels, documents, *, seed=42, hash_features=131072, max_chars=12_000):
    """Select a blend by validation macro AUC and refit each learner on training text."""
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    y = np.asarray(labels)
    train, prediction = list(training), list(documents)
    if (y.ndim != 2 or len(y) != len(train) or not y.shape[1] or not np.isin(y, [0, 1]).all()
            or not prediction or hash_features < 2 or max_chars < 1
            or any(not isinstance(text, str) for text in (*train, *prediction))):
        raise ValueError("Expected binary label columns, aligned text and a positive feature budget")
    y = y.astype(np.uint8)
    positives = y.sum(axis=0)
    if np.any(np.minimum(positives, len(y) - positives) < 2):
        raise ValueError("Each text label needs at least two positives and two negatives")
    # Separating examples with any positive label makes the majority/positive balance stable.
    fit, valid = train_test_split(np.arange(len(y)), stratify=y.any(axis=1), test_size=.2, random_state=seed)
    if any(np.any((part.sum(axis=0) == 0) | (part.sum(axis=0) == len(part))) for part in (y[fit], y[valid])):
        raise ValueError("Each label must have positive and negative examples in both split partitions")
    vectorizers = {
        "word": HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=hash_features,
                                  alternate_sign=False, norm=None, dtype=np.float32),
        "character": HashingVectorizer(analyzer="char_wb", ngram_range=(3, 4), n_features=hash_features,
                                       alternate_sign=False, norm=None, dtype=np.float32),
    }

    def learn(train_matrix, targets, predict_matrix):
        tfidf = TfidfTransformer(sublinear_tf=True)
        transformed = tfidf.fit_transform(train_matrix)
        prediction_matrix = tfidf.transform(predict_matrix)
        estimates = []
        for target in targets.T:
            classifier = SGDClassifier(loss="log_loss", alpha=1e-5, average=True, max_iter=18,
                                       tol=1e-3, random_state=seed)
            classifier.fit(transformed, target)
            estimates.append(classifier.predict_proba(prediction_matrix)[:, 1])
        return np.column_stack(estimates)

    validation, hashes = {}, {}
    for name, vectorizer in vectorizers.items():
        matrix = vectorizer.transform(text[:max_chars] for text in train)
        validation[name] = learn(matrix[fit], y[fit], matrix[valid])
        hashes[name] = matrix
    modes = {"word": 1., "character": 0., "blend": .5}
    scores = {
        name: float(roc_auc_score(y[valid], weight * validation["word"] + (1 - weight) * validation["character"],
                                  average="macro"))
        for name, weight in modes.items()
    }
    choice = max(scores, key=scores.get)
    algorithms = ("word", "character") if choice == "blend" else (choice,)
    estimates = [
        learn(hashes[name], y, vectorizers[name].transform(text[:max_chars] for text in prediction))
        for name in algorithms
    ]
    return {
        "selected": choice, "validation_macro_auc": scores, "validation_rows": len(valid),
        "positive_labels": positives.tolist(), "hash_features": hash_features,
        "probabilities": np.mean(estimates, axis=0),
    }
