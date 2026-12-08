"""Select histogram-boosted binary models on columnar mixed-type tables."""

import numpy as np


class ColumnEncoder:
    """Learn categorical vocabularies and fixed-width string features from training rows."""

    def __init__(self, frame):
        from pandas.api.types import is_numeric_dtype

        self.numeric = [name for name in frame if is_numeric_dtype(frame[name])]
        self.categories = {}
        self.tokens = {}
        for name in frame.columns.difference(self.numeric, sort=False):
            sample = frame[name].dropna().head(8192).astype(str)
            if sample.empty:
                continue
            if sample.nunique() <= 256:
                levels = frame[name].astype("string").dropna().unique()
                if len(levels) <= 256:
                    self.categories[name] = list(levels)
                    continue
            widths = sample.str.len().unique()
            if (len(widths) == 1 and 2 <= widths[0] <= 32
                    and sample.str.fullmatch("[A-Za-z0-9]+").all()
                    and len(set("".join(sample))) <= 32):
                self.tokens[name] = int(widths[0])

    def transform(self, frame, *, structured):
        from pandas import Categorical, DataFrame

        columns = [frame[name].to_numpy(dtype=np.float32, na_value=np.nan) for name in self.numeric]
        for name, levels in self.categories.items():
            columns.append(Categorical(frame[name].astype("string"), categories=levels))
        if structured:
            for name, width in self.tokens.items():
                values = frame[name].astype("string")
                valid = values.str.fullmatch(f"[A-Za-z0-9]{{{width}}}", na=False)
                encoded = values.where(valid, "").str.encode("ascii").to_numpy(dtype=f"S{width}")
                codes = encoded.view(np.uint8).reshape(-1, width)
                for position in codes.T:
                    columns.append(Categorical(position, categories=list(range(1, 128))))
                ordered = np.sort(codes, axis=1)
                distinct = 1 + np.count_nonzero(ordered[:, 1:] != ordered[:, :-1], axis=1)
                columns.append(np.where(valid.to_numpy(dtype=bool), distinct, np.nan).astype(np.float32))
        return DataFrame(dict(enumerate(columns)), copy=False)


def classify_large(train, labels, prediction, *, seed=42, rounds=600, threads=2, neural_epochs=0, trees=True):
    """Validate independent rows, select features by AUC, then refit on all labeled rows."""
    from pandas import isna
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    if (rounds < 1 or threads < 1 or neural_epochs < 0 or not (trees or neural_epochs)
            or train.shape[1] == 0 or not train.columns.is_unique
            or not train.columns.equals(prediction.columns) or not len(prediction)):
        raise ValueError("Expected aligned feature columns and a positive training budget")
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(train) or isna(labels).any():
        raise ValueError("Expected one nonmissing label per training row")
    classes, y, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(classes) != 2 or counts.min() < 5 or (
        labels.dtype.kind == "f" and not np.isfinite(labels).all()
    ):
        raise ValueError("Expected two classes with at least five finite labels per class")
    fit, valid = train_test_split(np.arange(len(y)), test_size=.15, stratify=y, random_state=seed)
    training, validation = train.iloc[fit], train.iloc[valid]
    encoder = ColumnEncoder(training)
    candidates = {}

    def learner(iterations):
        import lightgbm as lgb

        return lgb.LGBMClassifier(n_estimators=iterations, learning_rate=.08, num_leaves=96, max_bin=127,
                                  reg_lambda=.1, min_child_samples=30, verbosity=-1, n_jobs=threads,
                                  random_state=seed, deterministic=True, force_col_wise=True, metric="auc")

    tree_encodings = (False, True) if encoder.tokens else (False,)
    for structured in tree_encodings if trees else ():
        from lightgbm import early_stopping

        name = "structured_lightgbm" if structured else "lightgbm"
        x_fit = encoder.transform(training, structured=structured)
        x_valid = encoder.transform(validation, structured=structured)
        if x_fit.shape[1] == 0:
            continue
        model = learner(rounds).fit(
            x_fit, y[fit], eval_set=[(x_valid, y[valid])], eval_metric="auc",
            callbacks=[early_stopping(30, first_metric_only=True, verbose=False)],
        )
        probabilities = model.predict_proba(x_valid)[:, 1]
        candidates[name] = {"auc": float(roc_auc_score(y[valid], probabilities)),
                            "rounds": model.best_iteration_, "features": x_fit.shape[1],
                            "structured": structured}
    if neural_epochs:
        from studio.tabular_neural import fit_tabular_neural

        x_fit = encoder.transform(training, structured=True)
        x_valid = encoder.transform(validation, structured=True)
        if x_fit.shape[1]:
            neural = fit_tabular_neural(x_fit, y[fit], x_valid, epochs=neural_epochs,
                                        seed=seed, validation_labels=y[valid])
            candidates["periodic_resnet"] = {
                "auc": max(neural["validation_auc"]), "epochs": neural["epochs"],
                "features": x_fit.shape[1], "structured": True,
                "epoch_auc": neural["validation_auc"], "device": neural["device"],
            }
    if not candidates:
        raise ValueError("No usable numeric, categorical or fixed-width string features")
    selected = max(candidates, key=lambda name: candidates[name]["auc"])
    choice = candidates[selected]
    encoder = ColumnEncoder(train)
    fit_matrix = encoder.transform(train, structured=choice["structured"])
    predict_matrix = encoder.transform(prediction, structured=choice["structured"])
    if selected == "periodic_resnet":
        probabilities = fit_tabular_neural(fit_matrix, y, predict_matrix, epochs=choice["epochs"],
                                           seed=seed)["probabilities"]
    else:
        model = learner(choice["rounds"]).fit(fit_matrix, y)
        probabilities = model.predict_proba(predict_matrix)[:, 1]
    return {
        "selected": selected, "classes": classes.tolist(), "validation_rows": len(valid),
        "validation": candidates, "structured_columns": encoder.tokens,
        "probabilities": probabilities,
    }
