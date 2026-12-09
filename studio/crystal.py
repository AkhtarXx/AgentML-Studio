"""Composition and periodic-geometry features for crystal property regression."""

import numpy as np


def _summarize(result, key, values):
    if len(values):
        result[f"{key}_min"] = float(np.min(values))
        result[f"{key}_mean"] = float(np.mean(values))
        result[f"{key}_std"] = float(np.std(values))
        result[f"{key}_max"] = float(np.max(values))


def crystal_features(atoms):
    """Return composition and structural descriptors independent of site order and orientation."""
    from ase.data import atomic_masses, covalent_radii
    from ase.neighborlist import neighbor_list

    numbers = atoms.numbers
    if (not len(atoms) or atoms.cell.rank != 3 or not all(atoms.pbc)
            or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all()):
        raise ValueError("Expected a nonempty periodic crystal with finite coordinates")
    volume = atoms.get_volume()
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("Expected a periodic cell with positive finite volume")
    elements, counts = np.unique(numbers, return_counts=True)
    fractions = counts / len(atoms)
    composition = {f"element_{z}": float(fraction) for z, fraction in zip(elements, fractions, strict=True)}
    composition.update(elements=len(elements), composition_entropy=float(-sum(fractions * np.log(fractions))))
    for name, values in (("mass", atomic_masses[numbers]), ("number", numbers), ("radius", covalent_radii[numbers])):
        _summarize(composition, name, values)

    geometry = {"volume_per_atom": volume / len(atoms), "density_mass_per_a3": atoms.get_masses().sum() / volume}
    _summarize(geometry, "cell_length_ratio", atoms.cell.lengths() / np.cbrt(volume))
    _summarize(geometry, "cell_angle", atoms.cell.angles())
    center, neighbor, distances, vectors = neighbor_list("ijdD", atoms, 4.5)
    valid = distances > 1e-8
    center, neighbor, distances, vectors = (array[valid] for array in (center, neighbor, distances, vectors))
    if not len(distances):
        return composition, geometry
    radius_sum = covalent_radii[numbers[center]] + covalent_radii[numbers[neighbor]]
    reduced = distances / np.maximum(radius_sum, 1e-8)
    bonds = reduced < 1.3
    coordination = np.bincount(center[bonds], minlength=len(atoms))
    _summarize(geometry, "coordination", coordination)
    _summarize(geometry, "reduced_bond", reduced[bonds])

    for z in elements:
        _summarize(geometry, f"coordination_{z}", coordination[numbers == z])
    pairs = np.sort(np.column_stack((numbers[center], numbers[neighbor])), axis=1)
    for left, right in np.unique(pairs, axis=0):
        choose = (pairs[:, 0] == left) & (pairs[:, 1] == right)
        pair = f"pair_{left}_{right}"
        _summarize(geometry, pair, distances[choose & bonds])
        histogram, _ = np.histogram(distances[choose], bins=np.linspace(.5, 4.5, 17))
        geometry.update({f"{pair}_radial_{i}": float(value / len(atoms))
                         for i, value in enumerate(histogram) if value})
    histogram, _ = np.histogram(reduced, bins=np.linspace(.5, 2.5, 17))
    geometry.update({f"reduced_radial_{i}": float(value / len(atoms)) for i, value in enumerate(histogram)})

    order = np.lexsort((distances, center))
    bounds = np.searchsorted(center[order], np.arange(len(atoms) + 1))
    nearest = np.full((len(atoms), 6), np.nan)
    angles = []
    for index, (start, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        sites = order[start:min(end, start + nearest.shape[1])]
        nearest[index, :len(sites)] = distances[sites]
        if len(sites) and end - start > len(sites):
            neighbors = order[start:end]
            sites = neighbors[distances[neighbors] <= distances[sites[-1]] + 1e-8]
        unit = vectors[sites] / distances[sites, None]
        cosine = unit @ unit.T
        angles.append(cosine[np.triu_indices(len(sites), k=1)])
    for rank, values in enumerate(nearest.T, start=1):
        _summarize(geometry, f"neighbor_{rank}", values[np.isfinite(values)])
    _summarize(geometry, "neighbor_angle_cosine", np.concatenate(angles))
    for z in elements:
        _summarize(geometry, f"angle_{z}", np.concatenate([angles[i] for i in np.flatnonzero(numbers == z)]))
        for rank, values in enumerate(nearest[numbers == z, :3].T, start=1):
            _summarize(geometry, f"neighbor_{z}_{rank}", values[np.isfinite(values)])
    return composition, geometry


def crystal_feature_sets(records, structures):
    """Combine optional row metadata with per-crystal descriptors."""
    baseline, with_geometry = [], []
    for supplied, atoms in zip(records, structures, strict=True):
        composition, geometry = crystal_features(atoms)
        metadata = {f"metadata_{key}": value for key, value in supplied.items()}
        baseline.append({**metadata, **composition})
        with_geometry.append({**metadata, **composition, **geometry})
    return {"baseline": baseline, "geometry": with_geometry}


def predict_crystal_properties(training, labels, prediction, *, metric="rmsle", seed=42, threads=2):
    """Compare feature sets and regressors on a sealed validation split."""
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    targets = np.asarray(labels, dtype=float)
    if targets.ndim == 1:
        targets = targets[:, None]
    if (metric not in {"mae", "rmsle"} or targets.ndim != 2 or len(targets) < 10 or not targets.shape[1]
            or not np.isfinite(targets).all() or training.keys() != prediction.keys() or not training):
        raise ValueError("Expected finite outcomes and matching feature sets")
    if any(len(rows) != len(targets) for rows in training.values()):
        raise ValueError("Training features and labels must be aligned")
    sizes = {len(rows) for rows in prediction.values()}
    if len(sizes) != 1 or not min(sizes):
        raise ValueError("Prediction feature sets must cover the same nonempty set of rows")
    if metric == "rmsle" and (targets < 0).any():
        raise ValueError("RMSLE requires nonnegative targets")
    fit, valid = train_test_split(np.arange(len(targets)), test_size=.2, random_state=seed)
    values = np.log1p(targets) if metric == "rmsle" else targets

    candidates = {
        "extra_trees": lambda: ExtraTreesRegressor(n_estimators=240, max_features=.8, n_jobs=threads, random_state=seed),
        "histogram_boosting": lambda: HistGradientBoostingRegressor(
            max_iter=300, min_samples_leaf=12, l2_regularization=.1, early_stopping=False, random_state=seed),
        "rbf_ridge": lambda: make_pipeline(StandardScaler(), KernelRidge(alpha=.08, kernel="rbf")),
    }

    def score(actual, predicted):
        if metric == "rmsle":
            return float(np.sqrt(np.square(actual - np.maximum(predicted, 0)).mean()))
        return float(np.abs(actual - predicted).mean())

    results = {}
    for name, records in training.items():
        encoder = DictVectorizer(sparse=False)
        x_fit = encoder.fit_transform(records[i] for i in fit)
        x_valid = encoder.transform(records[i] for i in valid)
        for candidate, ctor in candidates.items():
            results[f"{name}/{candidate}"] = [
                score(target[valid], ctor().fit(x_fit, target[fit]).predict(x_valid))
                for target in values.T
            ]
    selected = [min(results, key=lambda name: results[name][i]) for i in range(targets.shape[1])]
    estimates = []
    for target, name in zip(values.T, selected, strict=True):
        feature_set, candidate = name.split("/")
        encoder = DictVectorizer(sparse=False)
        train_matrix = encoder.fit_transform(training[feature_set])
        test_matrix = encoder.transform(prediction[feature_set])
        fitted = candidates[candidate]().fit(train_matrix, target)
        estimates.append(fitted.predict(test_matrix))
    estimates = np.column_stack(estimates)
    if metric == "rmsle":
        estimates = np.expm1(np.maximum(estimates, 0))
    return {"selected": selected, "validation": results, "validation_rows": len(valid), "predictions": estimates}
