"""Select a regression model with or without paired-location distances."""

import numpy as np


def compare_location_regressors(features, target, prediction, baseline, fit, valid, refit, *, rounds, threads):
    """Compare on fixed validation rows and refit the selection on allowed rows."""
    import lightgbm as lgb
    from sklearn.metrics import root_mean_squared_error

    candidates = {"position_time": baseline, "position_time_distance": list(features.columns)}

    def model(iterations):
        return lgb.LGBMRegressor(n_estimators=iterations, learning_rate=.08, num_leaves=63,
                                 min_child_samples=70, n_jobs=threads, random_state=42,
                                 deterministic=True, force_col_wise=True, verbosity=-1)

    mean = float(np.mean(target[fit], dtype=np.float64))
    scores = {"mean": float(root_mean_squared_error(target[valid], np.full(len(valid), mean)))}
    iterations = {}
    for name, columns in candidates.items():
        estimator = model(rounds)
        fit_values = features.iloc[fit][columns]
        valid_values = features.iloc[valid][columns]
        estimator.fit(fit_values, target[fit], eval_set=[(valid_values, target[valid])], eval_metric="rmse",
                      callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)])
        scores[name] = float(root_mean_squared_error(target[valid], estimator.predict(valid_values)))
        iterations[name] = int(estimator.best_iteration_)

    selected = min(scores, key=scores.get)
    if selected == "mean":
        estimates = np.full(len(prediction), np.mean(target[refit], dtype=np.float64))
    else:
        columns = candidates[selected]
        final = model(iterations[selected]).fit(features.iloc[refit][columns], target[refit])
        estimates = final.predict(prediction[columns])
    return estimates, {"validation_rmse": scores, "best_iterations": iterations, "selected": selected}
