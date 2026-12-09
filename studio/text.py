"""Sparse multiclass text classification with validation-only model selection."""

from collections import Counter

import numpy as np


def classify_text(training, labels, documents, *, seed=42, max_features=100_000, metric="log_loss"):
    """Select using labeled training alone, then refit and predict unlabeled documents."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import log_loss, roc_auc_score
        from sklearn.model_selection import train_test_split
        from sklearn.naive_bayes import ComplementNB
    except ModuleNotFoundError as exc:
        if exc.name != "sklearn":
            raise
        raise ValueError("text classification requires the AgentML Studio text extra") from exc

    training, labels, documents = list(training), list(labels), list(documents)
    if len(training) != len(labels) or not documents or max_features < 1:
        raise ValueError("Text classification requires aligned labeled data, prediction documents and a positive feature limit")
    if any(not isinstance(doc, str) for doc in (*training, *documents)):
        raise ValueError("Classifier documents must be strings")
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("Text classifier labels must be nonempty strings")
    class_counts = Counter(labels)
    classes = sorted(class_counts)
    if len(classes) < 2 or min(class_counts.values()) < 2:
        raise ValueError("Text classification requires two or more classes with at least two examples each")
    if metric not in {"log_loss", "roc_auc"} or (metric == "roc_auc" and len(classes) != 2):
        raise ValueError("Use log_loss for any text classifier or roc_auc for binary classification")
    validation_size = max(len(classes), round(len(training) * .2))
    fit, valid, fit_y, valid_y = train_test_split(
        training, labels, random_state=seed, stratify=labels, test_size=validation_size,
    )
    if set(fit_y) != set(classes):
        raise ValueError("The validation split would remove a class from training")
    if metric == "roc_auc" and set(valid_y) != set(classes):
        raise ValueError("ROC AUC requires both classes in validation")

    def score(probabilities):
        if metric == "roc_auc":
            return float(roc_auc_score(np.asarray(valid_y) == classes[1], probabilities[:, 1]))
        return float(log_loss(valid_y, probabilities, labels=classes))

    def vectorizer(kind):
        settings = ({"analyzer": "char", "ngram_range": (3, 5)} if kind == "char"
                    else {"analyzer": "word", "ngram_range": (1, 2), "token_pattern": r"(?u)\b\w+\b"})
        return TfidfVectorizer(**settings, max_features=max_features, sublinear_tf=True)

    constructors = {
        "word_complement_nb": lambda: ComplementNB(alpha=.5),
        "word_logistic": lambda: LogisticRegression(max_iter=250),
        "char_logistic": lambda: LogisticRegression(max_iter=250),
    }
    fit_counts = Counter(fit_y)
    prior = np.array([fit_counts[label] / len(fit_y) for label in classes])
    trials = {"class_prior": score(np.tile(prior, (len(valid_y), 1)))}
    for kind in ("word", "char"):
        vect = vectorizer(kind)
        try:
            fit_matrix = vect.fit_transform(fit)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
            continue
        valid_matrix = vect.transform(valid)
        for name, constructor in constructors.items():
            if name.startswith(kind):
                estimator = constructor().fit(fit_matrix, fit_y)
                trials[name] = score(estimator.predict_proba(valid_matrix))

    select = max if metric == "roc_auc" else min
    selected = select(trials, key=trials.get)
    if selected == "class_prior":
        probabilities = np.tile([class_counts[label] / len(labels) for label in classes], (len(documents), 1))
    else:
        vect = vectorizer(selected.split("_", 1)[0])
        estimator = constructors[selected]().fit(vect.fit_transform(training), labels)
        probabilities = estimator.predict_proba(vect.transform(documents))
    return {
        "selected": selected, "classes": classes, "selection_metric": metric,
        "validation_rows": len(valid), f"validation_{metric}": trials,
        "probabilities": probabilities,
    }
