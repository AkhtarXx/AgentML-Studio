"""Hierarchical forecast reconciliation: summing matrix S + OLS/WLS/shrinkage MinT.

Wave 2 (TS batch), Item 2 — the reconciliation FIX the playbooks always advised
benchmarking first ("benchmark OLS/WLS/MinT (shrinkage) against bottom-up - do
not assume MinT wins", playbooks.py Round 7 honesty pass). Evidence
(Wickramasuriya, Athanasopoulos & Hyndman 2019, JASA, "Optimal forecast
reconciliation for hierarchical and grouped time series through trace
minimization"; FPP3 ch. 11): reconciliation "should always be preferred"; on
the FPP3 Australian-tourism test set the all-series MASE ordering was
MinT-shrink 0.98 < OLS 1.03 < base 1.04 < bottom-up 1.08 (Table 11.2
direction), and ALL pure top-down methods are biased (their aggregate forecast
is never the sum of their bottom forecasts). MinT can still WORSEN per-level
accuracy when the base forecasts are strong at the leaves — which is exactly
why the harness keeps the coherence CHECK (TS_GATE_08) independent of this FIX:
an incoherent hierarchy must still trip gate 08 even when reconciliation
exists, because reconciling garbage base forecasts yields confidently coherent
garbage.

Pure numpy + stdlib only. No randomness lives in this module — callers seed
their own fixtures — so every function is deterministic.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

BASE = "base"
BOTTOM_UP = "bottom_up"
OLS = "ols"
WLS = "wls"
MINT_SHRINK = "mint_shrink"
# Evaluation order for benchmark_reconciliation: the unreconciled base first,
# then the methods in increasing order of statistical machinery.
METHODS = (BASE, BOTTOM_UP, OLS, WLS, MINT_SHRINK)

# The DOCUMENTED FPP3 ch. 11 reference ordering (Australian-tourism test set,
# all-series MASE) the benchmark reports next to its own measured values —
# never substituted for them.
FPP3_ALL_SERIES_MASE = {"base": 1.04, "ols": 1.03, "bottom_up": 1.08, "mint_shrink": 0.98}
FPP3_ORDERING_NOTE = (
    "FPP3 ch. 11 (Australian tourism): MinT <= OLS <= base, bottom-up worst or comparable"
)

# The metadata keys the Wave 1 coverage audit consumes for per-level breakdowns
# (harness `_COVERAGE_LEVEL_META_KEYS`); the hierarchy definition REUSES the
# same convention so one metadata payload can serve both consumers.
LEVEL_META_KEYS = ("level_column", "level_columns")


class Hierarchy:
    """A hierarchical forecast structure: ordered level labels + the summing matrix.

    `summing_matrix` is the (n_series, n_bottom) 0/1 matrix S mapping bottom
    forecasts to every series: S @ bottom_forecasts = the coherent all-series
    vector. Row order: upper levels first (the root first of all), BOTTOM
    SERIES LAST — the last n_bottom rows of S are the identity, the convention
    Wickramasuriya et al. (2019) and FPP3 use. That identity block also
    guarantees S has full column rank, so every GLS system below is well
    posed; the validations that can fire are the structural ones (0/1 entries,
    the identity block, no all-zero rows, unique labels).
    """

    __slots__ = ("levels", "level_names", "summing_matrix", "_labels", "_label_index")

    def __init__(self, levels, level_names=None, summing_matrix=None):
        levels = tuple(tuple(str(label) for label in level) for level in levels)
        if len(levels) < 2:
            raise ValueError("a hierarchy needs at least two levels (a root and the bottom)")
        labels = [label for level in levels for label in level]
        if len(set(labels)) != len(labels):
            raise ValueError("hierarchy labels must be unique across all levels")
        n_series = len(labels)
        n_bottom = len(levels[-1])
        if n_bottom < 1:
            raise ValueError("the bottom level must contain at least one series")
        if summing_matrix is None:
            raise ValueError("summing_matrix is required (build one via Hierarchy.from_level_columns)")
        matrix = np.asarray(summing_matrix, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape != (n_series, n_bottom):
            raise ValueError(
                f"summing matrix must be ({n_series}, {n_bottom}) for these levels"
            )
        if not np.isin(matrix, (0.0, 1.0)).all():
            raise ValueError("the summing matrix must contain only 0/1 entries")
        if not np.array_equal(matrix[-n_bottom:], np.eye(n_bottom)):
            raise ValueError(
                "the last n_bottom rows of the summing matrix must be the identity "
                "(bottom series last - the bottom-up convention)"
            )
        if np.any(matrix.sum(axis=1) == 0.0):
            raise ValueError("every series must aggregate at least one bottom series")
        # No separate rank check: the identity block on the bottom rows already
        # implies full column rank (S = [A; I] carries I on its m columns).
        if level_names is None:
            level_names = tuple(f"level_{index + 1}" for index in range(len(levels)))
        else:
            level_names = tuple(str(name) for name in level_names)
            if len(level_names) != len(levels):
                raise ValueError("level_names must name every level")
        self.levels = levels
        self.level_names = level_names
        self.summing_matrix = matrix
        self._labels = tuple(labels)
        self._label_index = {label: index for index, label in enumerate(labels)}

    @property
    def labels(self) -> tuple[str, ...]:
        """All series labels, root first, bottom last."""
        return self._labels

    @property
    def label_index(self) -> dict[str, int]:
        """Label -> row index in the summing matrix / forecast-matrix order."""
        return dict(self._label_index)

    @property
    def n_series(self) -> int:
        return len(self._labels)

    @property
    def n_bottom(self) -> int:
        return len(self.levels[-1])

    @classmethod
    def from_level_columns(cls, level_columns, rows, level_names=None, total_label="Total"):
        """Build a nested hierarchy from ordered grouping columns over panel rows.

        `level_columns` is ordered coarse-to-fine (e.g. ("region_id", "state_id")):
        the bottom series are the distinct value tuples over all the columns,
        level k groups by the first k columns, and the root aggregates
        everything. Rows missing any level column are skipped (the Wave 1
        coverage audit tolerates the same rows). Nested hierarchies only —
        grouped (non-nested) structures such as state x category must pass an
        explicit summing matrix instead.
        """
        if isinstance(level_columns, str):
            level_columns = [level_columns]
        columns = tuple(str(column) for column in level_columns)
        if not columns:
            raise ValueError("at least one level column is required")
        usable = [
            row for row in rows
            if isinstance(row, Mapping) and all(column in row for column in columns)
        ]
        if not usable:
            raise ValueError(f"no row carries all level columns {columns}")
        bottom_keys = sorted({
            tuple(str(row[column]) for column in columns) for row in usable
        })
        levels: list[tuple[str, ...]] = [(total_label,)]
        rows_summing: list[np.ndarray] = [np.ones((1, len(bottom_keys)))]
        for depth in range(1, len(columns)):
            nodes = sorted({key[:depth] for key in bottom_keys})
            matrix = np.zeros((len(nodes), len(bottom_keys)))
            for node_index, node in enumerate(nodes):
                for bottom_index, key in enumerate(bottom_keys):
                    matrix[node_index, bottom_index] = 1.0 if key[:depth] == node else 0.0
            levels.append(tuple("/".join(node) for node in nodes))
            rows_summing.append(matrix)
        levels.append(tuple("/".join(key) for key in bottom_keys))
        rows_summing.append(np.eye(len(bottom_keys)))
        return cls(
            levels,
            level_names=level_names,
            summing_matrix=np.concatenate(rows_summing, axis=0),
        )

    @classmethod
    def from_metadata(cls, metadata, rows, level_names=None, total_label="Total"):
        """Build from the level_column/level_columns metadata convention.

        The SAME keys the Wave 1 coverage audit consumes (`level_column` as a
        single column, or `level_columns` as an ordered coarse-to-fine list).
        Returns None when the keys are absent; raises when the declared columns
        are absent from every row (an explicit hierarchy that cannot be built is
        an error, not a silent None).
        """
        meta = metadata if isinstance(metadata, Mapping) else {}
        declared = meta.get(LEVEL_META_KEYS[1])  # "level_columns"
        if isinstance(declared, str):
            declared = [declared]
        if not declared:
            single = meta.get(LEVEL_META_KEYS[0])  # "level_column"
            if isinstance(single, str) and single.strip():
                declared = [single]
        if not declared:
            return None
        return cls.from_level_columns(declared, rows, level_names=level_names, total_label=total_label)


def hierarchy_from_metadata(metadata, rows, level_names=None, total_label="Total") -> Hierarchy | None:
    """Module-level alias of :meth:`Hierarchy.from_metadata` (see it for docs)."""
    return Hierarchy.from_metadata(metadata, rows, level_names=level_names, total_label=total_label)


def structural_variances(hierarchy: Hierarchy) -> np.ndarray:
    """Structural WLS variances: series i aggregates k_i bottom series.

    Under uncorrelated equal-variance bottom-level forecast errors, an
    aggregate of k bottoms carries variance proportional to k — the FPP3 ch. 11
    "WLS" assumption (W = diag(k_1, ..., k_n) up to a scalar).
    """
    return hierarchy.summing_matrix.sum(axis=1)


def shrinkage_covariance(residuals) -> np.ndarray:
    """Ledoit–Wolf-style shrinkage of the base-forecast-error covariance (simplified).

    W_sample = (1/T) sum_t e_t e_t' — the UNCENTERED second moment: forecast
    errors are already deviations from the actuals, so the mean error (the base
    models' bias) is kept, not subtracted (documented simplification). The
    shrinkage target is the scaled identity mu*I with mu = tr(W_sample)/n, and
    the intensity is the Ledoit–Wolf (2004) ratio lambda = min(1, b2/d2) with
    d2 = ||W_sample - mu*I||_F^2 (distance from the spherical target) and
    b2 = (1/T^2) sum_t ||e_t e_t' - W_sample||_F^2 (the sampling noise of the
    sample covariance, computable in closed form). Returns
    W_shrunk = lambda*mu*I + (1 - lambda)*W_sample: when errors are few or
    noisy the estimate collapses toward sphericity; with abundant, strongly
    correlated errors it approaches the sample covariance. Deterministic.
    """
    errors = np.asarray(residuals, dtype=np.float64)
    if errors.ndim != 2 or errors.shape[0] < 2:
        raise ValueError("shrinkage_covariance needs a (T, n) residual matrix with T >= 2")
    if not np.isfinite(errors).all():
        raise ValueError("residuals must be finite - refusing to estimate from garbage")
    count, width = errors.shape
    sample = (errors.T @ errors) / count
    mu = float(np.trace(sample)) / width
    deviation = sample - mu * np.eye(width)
    d2 = float(np.sum(deviation * deviation))
    if d2 <= 0.0:
        return sample  # already spherical: nothing to shrink toward
    # b2 in closed form: sum_t ||e e' - W||^2 = sum_t (e.e)^2 - T*||W||^2.
    squared_norms = np.sum(errors * errors, axis=1)
    w_norm2 = float(np.sum(sample * sample))
    b2 = (float(np.sum(squared_norms * squared_norms)) - count * w_norm2) / (count * count)
    intensity = min(1.0, b2 / d2) if b2 > 0.0 else 0.0
    return intensity * mu * np.eye(width) + (1.0 - intensity) * sample


def _as_forecast_matrix(base_forecasts, hierarchy: Hierarchy) -> np.ndarray:
    """Accept (n, h) arrays or {label: values} dicts; validate and align to labels."""
    if isinstance(base_forecasts, Mapping):
        label_index = hierarchy.label_index
        missing = [label for label in hierarchy.labels if label not in base_forecasts]
        extra = [str(key) for key in base_forecasts if key not in label_index]
        if missing or extra:
            raise ValueError(
                f"base forecast labels do not match the hierarchy (missing: {missing}, unexpected: {extra})"
            )
        matrix = np.asarray(
            [np.asarray(base_forecasts[label], dtype=np.float64) for label in hierarchy.labels],
            dtype=np.float64,
        )
    else:
        matrix = np.asarray(base_forecasts, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(matrix.shape[0], 1)
    if matrix.ndim != 2 or matrix.shape[0] != hierarchy.n_series:
        raise ValueError(
            f"base forecasts must be ({hierarchy.n_series}, horizons) in label order "
            f"{list(hierarchy.labels)}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("base forecasts must be finite - refusing to reconcile garbage")
    return matrix


def reconcile(base_forecasts, hierarchy: Hierarchy, method, residuals=None, covariance=None):
    """Reconcile independent per-series base forecasts into coherent ones.

    base_forecasts: (n_series, horizons) array or {label: values} dict in
    `hierarchy.labels` order. Methods:
    - "bottom_up": S @ base[-n_bottom:] — aggregate the bottom rows upward;
      every upper base forecast is discarded (this is why bottom-up loses when
      the leaves are the noisiest series, FPP3 Table 11.2: worst all-series
      MASE 1.08). NOT a projection of the all-series vector.
    - "ols": P = S(S'S)^-1 S' with W = I (the MinT estimator under equal,
      uncorrelated error variances).
    - "wls": structural variances W = diag(k_i) (FPP3's WLS).
    - "mint_shrink": W = shrinkage_covariance(residuals) — the (T, n) matrix of
      one-step in-sample base-forecast errors — or the caller's `covariance`.
    All MinT variants are projections onto the coherent space range(S): the
    implied bottom forecast is z = (S'W^-1S)^-1 S'W^-1 y and the reconciled
    vector is S @ z, coherent by construction.
    """
    forecasts = _as_forecast_matrix(base_forecasts, hierarchy)
    matrix = hierarchy.summing_matrix
    bottom = hierarchy.n_bottom
    if method == BOTTOM_UP:
        return matrix @ forecasts[-bottom:]
    if method == OLS:
        normal = matrix.T @ matrix
        moment = matrix.T @ forecasts
    elif method == WLS:
        weights = structural_variances(hierarchy)
        normal = (matrix * (1.0 / weights)[:, None]).T @ matrix
        moment = matrix.T @ (forecasts / weights[:, None])
    elif method == MINT_SHRINK:
        if covariance is None:
            covariance = shrinkage_covariance(residuals)
        else:
            covariance = np.asarray(covariance, dtype=np.float64)
            if covariance.shape != (hierarchy.n_series, hierarchy.n_series):
                raise ValueError(
                    f"covariance must be ({hierarchy.n_series}, {hierarchy.n_series})"
                )
            if not np.isfinite(covariance).all():
                raise ValueError("covariance must be finite - refusing to reconcile garbage")
        try:
            inverse_times_s = np.linalg.solve(covariance, matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                "the covariance estimate is singular; provide more residual observations "
                "or a shrunk covariance"
            ) from error
        normal = matrix.T @ inverse_times_s
        moment = inverse_times_s.T @ forecasts
    else:
        raise ValueError(f"unknown reconciliation method '{method}' (expected one of {METHODS[1:]})")
    try:
        implied_bottom = np.linalg.solve(normal, moment)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "the GLS system S'W^-1S is singular; the hierarchy structure and the "
            "covariance estimate are incompatible"
        ) from error
    return matrix @ implied_bottom


def is_coherent(forecasts, hierarchy: Hierarchy, atol: float = 1e-8) -> bool:
    """True when a (n_series, horizons) forecast satisfies S @ bottom == itself."""
    matrix = _as_forecast_matrix(forecasts, hierarchy)
    return bool(np.allclose(hierarchy.summing_matrix @ matrix[-hierarchy.n_bottom:], matrix, atol=atol))


def projection_matrix(hierarchy: Hierarchy, method, residuals=None, covariance=None) -> np.ndarray:
    """The (n, n) reconciliation map for bottom_up / ols / wls / mint_shrink.

    For the MinT variants P = S(S'W^-1S)^-1S'W^-1 with W = I (ols), diag(k_i)
    (wls) or the shrinkage covariance (mint_shrink; pass `residuals` or
    `covariance`). bottom_up maps y -> S @ y_bottom (the bottom-row picker
    stacked under S): a linear map but NOT a projection - it is not idempotent
    on the all-series vector, which is exactly why it discards upper-level
    information. Built by reconciling the identity matrix, so P @ y and
    reconcile(y) can never diverge.
    """
    identity = np.eye(hierarchy.n_series)
    return reconcile(identity, hierarchy, method, residuals=residuals, covariance=covariance)


def seasonal_position_forecaster(history, horizons, season=4, cycles=4, statistic="median"):
    """Flat per-season-position statistic over the trailing `cycles` complete cycles.

    Causal: only observations strictly before the forecast origin enter a
    position's estimate. `statistic="median"` (the default) is the base method
    for benchmark_reconciliation — robust, and crucially NOT additive: the
    median of sums is not the sum of medians, so independent per-series
    medians produce INCOHERENT base forecasts from a coherent history, which
    is what a reconciliation benchmark needs. A LINEAR per-series base (the
    per-position mean) maps a coherent history to coherent base forecasts and
    every reconciliation degenerates to the identity — per-series OPTIMIZED
    ETS (FPP3's choice) breaks coherence exactly the way the median does.
    `statistic="mean"` gives the classic linear seasonal mean for callers who
    want it (with the degeneracy documented here).
    """
    values = np.asarray(history, dtype=np.float64)
    if values.ndim != 1 or values.size < season:
        raise ValueError("the seasonal-position forecaster needs a 1-D history of >= one full season")
    if statistic not in ("median", "mean"):
        raise ValueError(f"unknown statistic '{statistic}' (expected 'median' or 'mean')")
    window = min(values.size, season * max(1, cycles))
    tail = values[-window:]
    tail_positions = (np.arange(tail.size) + values.size - tail.size) % season
    forecasts = []
    for step in range(horizons):
        position = (values.size + step) % season
        same_position = tail[tail_positions == position]
        if same_position.size == 0:
            raise ValueError("the trailing window does not cover every season position")
        if statistic == "median":
            forecasts.append(float(np.median(same_position)))
        else:
            forecasts.append(float(same_position.mean()))
    return np.asarray(forecasts, dtype=np.float64)


def _in_sample_residuals(history_matrix, season=4, cycles=4, statistic="median"):
    """One-step-ahead in-sample errors of the seasonal-position base.

    For every t >= window: e_t = y_t - stat(y_{t'} over the trailing window
    with position(t') == position(t)). Column order matches the input matrix;
    returns (T_valid, n_series). Strictly causal: only observations before t
    enter each prediction, so the covariance estimate never sees the future.
    """
    matrix = np.asarray(history_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("history must be a (n_series, steps) matrix")
    window = season * max(1, cycles)
    if matrix.shape[1] <= window:
        raise ValueError("history is too short for the in-sample residual window")
    residuals = []
    for step in range(window, matrix.shape[1]):
        prediction = np.asarray([
            seasonal_position_forecaster(
                matrix[series, :step], 1, season=season, cycles=cycles, statistic=statistic
            )[0]
            for series in range(matrix.shape[0])
        ], dtype=np.float64)
        residuals.append(matrix[:, step] - prediction)
    return np.asarray(residuals, dtype=np.float64)


def benchmark_reconciliation(
    history,
    hierarchy: Hierarchy,
    horizons: int = 4,
    origins: int = 8,
    season: int = 4,
    base_cycles: int = 4,
    base_forecaster: Callable[[Sequence[float], int], Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Run base vs bottom-up vs OLS vs WLS vs MinT-shrink on a hierarchy (benchmark-first).

    Rolling-origin evaluation on each series' tail: the last
    (origins - 1 + horizons) observations form the evaluation region; origin o
    trains on everything before it, forecasts `horizons` steps ahead, and every
    method's errors accumulate per series across origins. MASE scales come from
    each series' TRAINING portion (the seasonal naive, FPP3-style); a zero
    scale (constant training window) aborts honestly rather than fabricating a
    division. MinT-shrink re-estimates the shrinkage covariance at every
    origin from that origin's strictly-past in-sample residuals — no future
    information ever enters W. `history` is {label: values} in
    `hierarchy.labels` order (or an (n_series, steps) matrix); the actuals must
    be coherent — this is a reconciliation benchmark, not a coherence check
    (TS_GATE_08 owns that).

    The report carries per-level MASE/RMSE and the per-level accuracy DELTAS vs
    base (the benchmark-first pattern), the measured all-series ordering next to
    the DOCUMENTED FPP3 Table 11.2 reference numbers, and each method's
    coherence flag. It reports honestly: if MinT-shrink loses to OLS on a given
    hierarchy, the measured numbers say so — the FPP3 ordering is a reference,
    never a template.
    """
    if isinstance(history, Mapping):
        matrix = _as_forecast_matrix(history, hierarchy)
    else:
        matrix = _as_forecast_matrix(np.asarray(history, dtype=np.float64), hierarchy)
    if horizons < 1 or origins < 1 or season < 1:
        raise ValueError("horizons, origins and season must be positive")
    evaluation_length = origins - 1 + horizons
    # The residual window must leave at least max(season, n_series) valid
    # one-step rows so the (T, n) sample covariance has full rank.
    minimum_length = (
        evaluation_length + season * max(1, base_cycles) + max(season, hierarchy.n_series)
    )
    if matrix.shape[1] < minimum_length:
        raise ValueError(
            f"history of {matrix.shape[1]} steps is shorter than the minimum "
            f"{minimum_length} (evaluation region + residual window + MASE scale)"
        )
    if base_forecaster is None:
        def base_forecaster(series, steps):
            # The per-position MEDIAN default: not additive, so independent
            # per-series base forecasts come out INCOHERENT from a coherent
            # history — reconciliation has something to reconcile (a linear
            # base would degenerate every method to the identity; see
            # seasonal_position_forecaster's docstring).
            return seasonal_position_forecaster(
                series, steps, season=season, cycles=base_cycles, statistic="median"
            )
    n_series = hierarchy.n_series
    train_end = matrix.shape[1] - evaluation_length
    # MASE scale per series: mean |seasonal difference| over the TRAINING portion.
    scales = np.mean(
        np.abs(matrix[:, season:train_end] - matrix[:, :train_end - season]), axis=1
    )
    if not np.isfinite(scales).all() or np.any(scales <= 0.0):
        raise ValueError(
            "MASE is undefined on a constant training window (naive scale 0) - "
            "the benchmark refuses to fabricate a scale"
        )

    absolute_errors = {method: np.zeros(n_series) for method in METHODS}
    squared_errors = {method: np.zeros(n_series) for method in METHODS}
    counts = {method: 0 for method in METHODS}
    coherent_flags: dict[str, list[bool]] = {method: [] for method in METHODS}
    for origin in range(origins):
        cutoff = train_end + origin
        training = matrix[:, :cutoff]
        actual = matrix[:, cutoff:cutoff + horizons]
        base = np.asarray(
            [base_forecaster(training[series], horizons) for series in range(n_series)],
            dtype=np.float64,
        ).reshape(n_series, horizons)
        residuals = _in_sample_residuals(training, season=season, cycles=base_cycles, statistic="median")
        produced = {BASE: base}
        for method in METHODS[1:]:
            produced[method] = reconcile(base, hierarchy, method, residuals=residuals)
        for method, forecast in produced.items():
            error = forecast - actual
            absolute_errors[method] += np.abs(error).sum(axis=1)
            squared_errors[method] += np.square(error).sum(axis=1)
            counts[method] += horizons
            coherent_flags[method].append(is_coherent(forecast, hierarchy))

    per_series_mase = {
        method: (absolute_errors[method] / counts[method] / scales).tolist() for method in METHODS
    }
    per_series_rmse = {
        method: np.sqrt(squared_errors[method] / counts[method]).tolist() for method in METHODS
    }
    level_rows = {
        level_name: [hierarchy.label_index[label] for label in level]
        for level_name, level in zip(hierarchy.level_names, hierarchy.levels)
    }
    per_level_mase = {
        level_name: {
            method: float(np.mean([per_series_mase[method][index] for index in indices]))
            for method in METHODS
        }
        for level_name, indices in level_rows.items()
    }
    per_level_rmse = {
        level_name: {
            method: float(np.mean([per_series_rmse[method][index] for index in indices]))
            for method in METHODS
        }
        for level_name, indices in level_rows.items()
    }
    deltas = {
        level_name: {
            method: float(per_level_mase[level_name][method] - per_level_mase[level_name][BASE])
            for method in METHODS
        }
        for level_name in level_rows
    }
    all_series_mase = {
        method: float(np.mean(per_series_mase[method])) for method in METHODS
    }
    measured_order = sorted(METHODS, key=lambda method: (all_series_mase[method], method))
    return {
        "schema_version": 1,
        "hierarchy": {
            "labels": list(hierarchy.labels),
            "levels": [list(level) for level in hierarchy.levels],
            "level_names": list(hierarchy.level_names),
            "n_series": hierarchy.n_series,
            "n_bottom": hierarchy.n_bottom,
        },
        "season": season,
        "horizons": horizons,
        "origins": origins,
        "methods": list(METHODS),
        "all_series_mase": all_series_mase,
        "measured_ordering": measured_order,
        "per_level_mase": per_level_mase,
        "per_level_rmse": per_level_rmse,
        "delta_vs_base": deltas,
        "per_series_mase": per_series_mase,
        "coherent": {
            method: bool(all(coherent_flags[method])) for method in METHODS
        },
        "fpp3_reference": {
            "all_series_mase": dict(FPP3_ALL_SERIES_MASE),
            "ordering": FPP3_ORDERING_NOTE,
            "source": (
                "Wickramasuriya, Athanasopoulos & Hyndman (2019, JASA); FPP3 ch. 11 "
                "(Australian-tourism test set, Table 11.2 direction)"
            ),
            "note": (
                "documented reference ordering, never a template: benchmark this hierarchy's "
                "own numbers before adopting any reconciliation method (do not assume MinT wins)"
            ),
        },
    }
