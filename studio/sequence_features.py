"""Causal features for consecutive observations of independent sequences."""

import numpy as np


def causal_history(time, signal, starts, *, lags=(1, 2, 4, 8)):
    """Return history features in row order, resetting at each marked group start."""
    time = np.asarray(time, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float32)
    starts = np.asarray(starts, dtype=bool)
    if (time.ndim != 1 or not len(time) or signal.shape != time.shape or starts.shape != time.shape
            or not starts[0] or not np.isfinite(time).all()):
        raise ValueError("Require aligned nonempty vectors, finite time and a marked first row")
    signal = np.where(np.isfinite(signal), signal, np.nan)
    lags = tuple(lags)
    if len(set(lags)) != len(lags) or any(not isinstance(lag, (int, np.integer)) or lag < 1 for lag in lags):
        raise ValueError("Lags must be distinct positive integers")

    positions = np.arange(len(time))
    origin = np.maximum.accumulate(np.where(starts, positions, 0))
    step = positions - origin
    delta = np.diff(time, prepend=time[0])
    delta[starts] = 0
    if (delta < 0).any():
        raise ValueError("Time must be nondecreasing within each sequence")

    previous = signal[np.maximum(positions - 1, origin)]
    known = np.isfinite(signal) & np.isfinite(previous)
    area = np.where(known, .5 * (signal.astype(np.float64) + np.where(known, previous, 0)), 0) * delta
    observed = np.where(known, delta, 0)
    edges = np.r_[np.flatnonzero(starts), len(time)]
    for start, stop in zip(edges[:-1], edges[1:]):
        np.cumsum(area[start:stop], out=area[start:stop])
        np.cumsum(observed[start:stop], out=observed[start:stop])
    features = {
        "step": step.astype(np.float32),
        "elapsed": (time - time[origin]).astype(np.float32),
        "time_delta": delta.astype(np.float32),
        "integral": area.astype(np.float32),
        "integrated_duration": observed.astype(np.float32),
    }
    for lag in lags:
        historical = signal[np.maximum(positions - lag, origin)].copy()
        historical[step < lag] = np.nan
        features[f"lag_{lag}"] = historical
        features[f"change_{lag}"] = signal - historical
    return features


class OperatingRegimeScaler:
    """Fit operating clusters and within-cluster sensor statistics on training rows."""

    def __init__(self, settings, sensors, *, regimes, seed=42):
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        settings = np.asarray(settings, dtype=np.float64)
        sensors = np.asarray(sensors, dtype=np.float64)
        if settings.ndim != 2 or sensors.ndim != 2 or len(settings) != len(sensors):
            raise ValueError("Operating settings and sensor arrays must have aligned rows")
        self.settings_scale = StandardScaler().fit(settings)
        self.clustering = KMeans(n_clusters=regimes, n_init=10, random_state=seed)
        groups = self.clustering.fit_predict(self.settings_scale.transform(settings))
        samples = [sensors[groups == index] for index in range(regimes)]
        if any(not len(sample) for sample in samples):
            raise ValueError("Each operating regime must have training rows")
        centers = []
        scales = []
        for sample in samples:
            observed = np.isfinite(sample)
            support = np.maximum(observed.sum(axis=0), 1)
            center = np.where(observed, sample, 0).sum(axis=0) / support
            variance = np.square(np.where(observed, sample - center, 0)).sum(axis=0) / support
            centers.append(center)
            scales.append(np.sqrt(variance))
        self.centers = np.stack(centers)
        std = np.stack(scales)
        self.scales = np.where(std > 1e-9, std, 1)

    def transform(self, settings, sensors):
        """Apply frozen cluster centroids and sensor statistics in input row order."""
        settings = np.asarray(settings, dtype=np.float64)
        sensors = np.asarray(sensors, dtype=np.float64)
        if settings.ndim != 2 or sensors.shape != (len(settings), self.centers.shape[1]):
            raise ValueError("Operating settings and sensor arrays must match the fitted schema")
        groups = self.clustering.predict(self.settings_scale.transform(settings))
        return (np.where(np.isfinite(sensors), sensors, np.nan) - self.centers[groups]) / self.scales[groups]
