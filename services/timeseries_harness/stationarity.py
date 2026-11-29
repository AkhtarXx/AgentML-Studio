"""Pure-Python stationarity tests: Augmented Dickey-Fuller (ADF) + KPSS.

Implemented with stdlib arithmetic (no scipy/statsmodels):
- ADF: OLS regression of `dy_t` on `[1, y_{t-1}, dy_{t-1..t-k}]` solved via normal
  equations (Gaussian elimination), lag order chosen by AIC over `0..maxlag`
  (Schwert upper bound). The decision uses the OLS t-statistic, which is the statistic
  the hard-coded MacKinnon (1994) asymptotic critical values are calibrated for; a
  Newey-West HAC (1980) t-statistic is reported alongside for robustness.
- KPSS: eta = sum of squared demeaned partial sums / (n^2 * long-run variance), with
  the Newey-West automatic bandwidth `l = 4 * (n/100)^(1/4)` and Kwiatkowski et al.
  (1992) level-stationary critical values.

`stationarity_regime` combines both tests into the joint 2x2 diagnosis recommended by
FPP3 section 8.7 (Hyndman & Athanasopoulos): Stationary / Unit-root / Trend-stationary
/ Inconclusive.

Sample-size guard: both tests need reasonably long contiguous series; callers should
fall back to heuristic screens below ~40 observations (per the timeseries best-practice
research, Rec 5).

Round 5 (real-data P1-5) wall-clock guard: the pure-Python AIC loop is O(maxlag * n *
p^2) — measured at ~18s for the 2,820-observation monthly-sunspot history — so both
tests accept `time_budget_s`; when the budget is exhausted they raise
`StationarityTimeBudgetExceeded` at checkpoint boundaries so the caller can fall back
to the heuristic screen *and say so honestly* instead of stalling the pipeline. All
checkpoint restructurings preserve the exact original floating-point operation order,
so budget-free pure-path results are bit-identical to the pre-Round-5 implementation.

Round 5 (real-data P1-5) large-sample fast path: for series of >= 600 observations the
ADF AIC search and HAC covariance run on numpy linear algebra (guarded import — the
pure path remains the fallback when numpy is unavailable). Small samples keep the pure
reference path bit-identically (the exact-value regression tests pin it); the two
paths agree statistically (same model selection rule, same estimators) but may differ
in the last floating-point ulps, which the 4-decimal reporting absorbs.
"""

from __future__ import annotations

import math
import time
from typing import Any

try:  # Round 5 (P1-5): guarded optional numpy fast path for long series.
    import numpy as _np
except Exception:  # pragma: no cover - numpy is optional for this module
    _np = None

# Below this observation count the bit-exact pure-Python path is used (the pinned
# exact-value regression tests live at n <= 120); above it, numpy takes over.
_ADF_NUMPY_MIN_OBS = 600


class StationarityTimeBudgetExceeded(Exception):
    """Raised when a stationarity test exceeds its wall-clock time budget (Round 5)."""

# MacKinnon (1994) asymptotic critical values for the ADF t-statistic, constant-only case.
ADF_CRITICAL_1PCT = -3.43
ADF_CRITICAL_5PCT = -2.86
ADF_CRITICAL_10PCT = -2.57

# Kwiatkowski-Phillips-Schmidt-Shin (1992) critical values, level-stationary case.
KPSS_CRITICAL_1PCT = 0.739
KPSS_CRITICAL_5PCT = 0.463
KPSS_CRITICAL_10PCT = 0.347


def _solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Solve a small dense linear system by Gauss-Jordan elimination (pure Python)."""
    size = len(matrix)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        piv = aug[col][col]
        for r in range(size):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col] / piv
                for c in range(col, size + 1):
                    aug[r][c] -= factor * aug[col][c]
    return [aug[i][size] / aug[i][i] for i in range(size)]


def _invert(matrix: list[list[float]]) -> list[list[float]] | None:
    """Invert a small dense matrix by Gauss-Jordan elimination (pure Python)."""
    size = len(matrix)
    aug = [list(matrix[i]) + [1.0 if j == i else 0.0 for j in range(size)] for i in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        piv = aug[col][col]
        aug[col] = [v / piv for v in aug[col]]
        for r in range(size):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * size)]
    return [row[size:] for row in aug]


def _adf_test_numpy(
    values: list[float],
    maxlag: int | None,
    time_budget_s: float | None,
) -> dict[str, Any] | None:
    """Round 5 (P1-5) numpy implementation of the ADF test for long series.

    Identical estimator, model selection, and output contract as the pure path:
    regress dy_i on [1, y_i, dy_{i-1..i-k}] for i = k..n-2, AIC over 0..maxlag
    (Schwert bound), OLS t-statistic on gamma with a Newey-West HAC variant.
    """
    np = _np
    n = len(values)
    y = np.asarray(values, dtype=float)
    d = y[1:] - y[:-1]  # d[i] = dy_{i+1} (0-indexed levels), matching the pure path
    if maxlag is None:
        maxlag = int(round(12.0 * (n / 100.0) ** 0.25))  # Schwert upper bound
    maxlag = max(0, min(int(maxlag), (n - 3) // 3))

    deadline = time.perf_counter() + float(time_budget_s) if time_budget_s is not None else None

    def _check_time() -> None:
        if deadline is not None and time.perf_counter() > deadline:
            raise StationarityTimeBudgetExceeded(
                f"ADF regression exceeded the {time_budget_s}s wall-clock budget"
            )

    best: dict[str, Any] | None = None
    for k in range(0, maxlag + 1):
        _check_time()
        t_obs = n - 1 - k
        if t_obs < 8:
            break
        cols = [np.ones(t_obs), y[k : n - 1]]
        for j in range(1, k + 1):
            cols.append(d[k - j : n - 1 - j])
        X = np.column_stack(cols)
        target = d[k : n - 1]
        xtx = X.T @ X
        xty = X.T @ target
        try:
            beta = np.linalg.solve(xtx, xty)
        except np.linalg.LinAlgError:
            continue
        resid = target - X @ beta
        rss = float(resid @ resid)
        raw_ss = float(target @ target)
        if raw_ss <= 1e-300 or rss <= 1e-12 * raw_ss:
            continue
        aic = t_obs * math.log(rss / t_obs) + 2.0 * (k + 2)
        if best is None or aic < best["aic"]:
            best = {"aic": aic, "k": k, "X": X, "target": target, "beta": beta, "xtx": xtx, "rss": rss}

    if best is None:
        return None
    p = best["k"] + 2
    X = best["X"]
    t_obs = X.shape[0]
    dof = t_obs - p
    if dof <= 0:
        return None
    s2 = best["rss"] / dof
    try:
        xtx_inv = np.linalg.inv(best["xtx"])
    except np.linalg.LinAlgError:
        return None
    gamma = float(best["beta"][1])
    se_gamma = math.sqrt(max(float(s2 * xtx_inv[1, 1]), 0.0))
    if se_gamma < 1e-12:
        return None
    t_stat = gamma / se_gamma

    # Newey-West HAC t-statistic (bartlett weights, bandwidth = 4*(T/100)^(2/9)).
    _check_time()
    resid = best["target"] - X @ best["beta"]
    l_hac = max(1, int(4.0 * (t_obs / 100.0) ** (2.0 / 9.0)))
    meat = X.T @ ((resid**2)[:, None] * X)
    for j in range(1, min(l_hac, t_obs - 1) + 1):
        _check_time()
        w = 1.0 - j / (l_hac + 1.0)
        wgt = resid[j:] * resid[:-j]
        m = X[j:].T @ (wgt[:, None] * X[:-j])
        meat = meat + w * (m + m.T)
    hac_var = float(xtx_inv[1, :] @ meat @ xtx_inv[:, 1])
    t_hac = gamma / math.sqrt(max(hac_var, 1e-300)) if hac_var > 0 else None

    return {
        "t_stat": round(t_stat, 4),
        "t_stat_hac_newey_west": round(t_hac, 4) if t_hac is not None else None,
        "used_lag": best["k"],
        "nobs": t_obs,
        "critical_1pct": ADF_CRITICAL_1PCT,
        "critical_5pct": ADF_CRITICAL_5PCT,
        "critical_10pct": ADF_CRITICAL_10PCT,
        "reject_unit_root_5pct": t_stat < ADF_CRITICAL_5PCT,
    }


def adf_test(
    values: list[float],
    maxlag: int | None = None,
    time_budget_s: float | None = None,
) -> dict[str, Any] | None:
    """Augmented Dickey-Fuller unit-root test (H0: unit root) with AIC lag selection.

    Returns None when the sample is too short or the design matrix is degenerate.
    Raises StationarityTimeBudgetExceeded when `time_budget_s` is exhausted (Round 5).
    """
    n = len(values)
    if n < 12:
        return None
    if _np is not None and n >= _ADF_NUMPY_MIN_OBS:
        try:
            return _adf_test_numpy(values, maxlag, time_budget_s)
        except StationarityTimeBudgetExceeded:
            raise
        except Exception:
            pass  # fall through to the pure reference path on unexpected issues
    y = [float(v) for v in values]
    d = [y[i] - y[i - 1] for i in range(1, n)]  # d[i] = dy_{i+1} (0-indexed levels)
    if maxlag is None:
        maxlag = int(round(12.0 * (n / 100.0) ** 0.25))  # Schwert upper bound
    maxlag = max(0, min(int(maxlag), (n - 3) // 3))

    deadline = (time.perf_counter() + float(time_budget_s)) if time_budget_s is not None else None

    def _check_time() -> None:
        if deadline is not None and time.perf_counter() > deadline:
            raise StationarityTimeBudgetExceeded(
                f"ADF regression exceeded the {time_budget_s}s wall-clock budget"
            )

    best: dict[str, Any] | None = None
    for k in range(0, maxlag + 1):
        _check_time()
        # Regress dy_i on [1, y_i, dy_{i-1}, ..., dy_{i-k}] for i = k..n-2.
        rows = [[1.0, y[i]] + [d[i - j] for j in range(1, k + 1)] for i in range(k, n - 1)]
        t_obs = len(rows)
        if t_obs < 8:
            break
        target = [d[i] for i in range(k, n - 1)]
        p = k + 2
        xtx: list[list[float]] = []
        for a in range(p):
            _check_time()
            xtx_row: list[float] = []
            for b in range(p):
                s = 0
                for r in rows:
                    s += r[a] * r[b]
                xtx_row.append(s)
            xtx.append(xtx_row)
        xty: list[float] = []
        for a in range(p):
            _check_time()
            s = 0
            for i in range(t_obs):
                s += rows[i][a] * target[i]
            xty.append(s)
        beta = _solve_linear(xtx, xty)
        if beta is None:
            continue
        rss = 0
        for i in range(t_obs):
            if deadline is not None and (i & 511) == 0:
                _check_time()
            pred = 0
            for a in range(p):
                pred += rows[i][a] * beta[a]
            rss += (target[i] - pred) ** 2
        raw_ss = 0
        for t in target:
            raw_ss += t * t
        # Skip numerically degenerate candidates: a perfectly deterministic series can be
        # explained exactly by enough lags (rss ~ 0), which collapses the coefficient SE.
        if raw_ss <= 1e-300 or rss <= 1e-12 * raw_ss:
            continue
        aic = t_obs * math.log(rss / t_obs) + 2.0 * p
        if best is None or aic < best["aic"]:
            best = {"aic": aic, "k": k, "rows": rows, "target": target, "beta": beta, "xtx": xtx, "rss": rss}

    if best is None:
        return None
    p = best["k"] + 2
    t_obs = len(best["rows"])
    dof = t_obs - p
    if dof <= 0:
        return None
    s2 = best["rss"] / dof
    xtx_inv = _invert(best["xtx"])
    if xtx_inv is None:
        return None
    gamma = best["beta"][1]
    se_gamma = math.sqrt(max(s2 * xtx_inv[1][1], 0.0))
    if se_gamma < 1e-12:
        return None
    t_stat = gamma / se_gamma

    # Newey-West HAC t-statistic (bartlett weights, bandwidth = 4*(T/100)^(2/9)).
    _check_time()
    resid: list[float] = []
    for i in range(t_obs):
        if deadline is not None and (i & 1023) == 0:
            _check_time()
        acc = 0
        for a in range(p):
            acc += best["rows"][i][a] * best["beta"][a]
        resid.append(best["target"][i] - acc)
    l_hac = max(1, int(4.0 * (t_obs / 100.0) ** (2.0 / 9.0)))
    meat = [[0.0] * p for _ in range(p)]
    for i in range(t_obs):
        if deadline is not None and (i & 63) == 0:
            _check_time()
        for a in range(p):
            xa = best["rows"][i][a]
            for b in range(p):
                meat[a][b] += (resid[i] ** 2) * xa * best["rows"][i][b]
    for j in range(1, min(l_hac, t_obs - 1) + 1):
        _check_time()
        w = 1.0 - j / (l_hac + 1.0)
        for i in range(j, t_obs):
            if deadline is not None and (i & 255) == 0:
                _check_time()
            for a in range(p):
                for b in range(p):
                    cross = resid[i] * resid[i - j] * (
                        best["rows"][i][a] * best["rows"][i - j][b]
                        + best["rows"][i - j][a] * best["rows"][i][b]
                    )
                    meat[a][b] += w * cross
    hac_var = sum(
        xtx_inv[1][a] * meat[a][b] * xtx_inv[b][1] for a in range(p) for b in range(p)
    )
    t_hac = gamma / math.sqrt(max(hac_var, 1e-300)) if hac_var > 0 else None

    return {
        "t_stat": round(t_stat, 4),
        "t_stat_hac_newey_west": round(t_hac, 4) if t_hac is not None else None,
        "used_lag": best["k"],
        "nobs": t_obs,
        "critical_1pct": ADF_CRITICAL_1PCT,
        "critical_5pct": ADF_CRITICAL_5PCT,
        "critical_10pct": ADF_CRITICAL_10PCT,
        "reject_unit_root_5pct": t_stat < ADF_CRITICAL_5PCT,
    }


def kpss_test(
    values: list[float],
    lags: int | None = None,
    time_budget_s: float | None = None,
) -> dict[str, Any] | None:
    """KPSS test (H0: level-stationary) with a Newey-West long-run variance.

    The long-run variance is estimated on the demeaned levels (the residuals of the
    constant-only level regression), with Bartlett weights and the Newey-West
    'auto' bandwidth `4 * (n/100)^(1/4)` (Kwiatkowski et al. 1992).
    Raises StationarityTimeBudgetExceeded when `time_budget_s` is exhausted (Round 5).
    """
    n = len(values)
    if n < 12:
        return None
    deadline = (time.perf_counter() + float(time_budget_s)) if time_budget_s is not None else None

    def _check_time() -> None:
        if deadline is not None and time.perf_counter() > deadline:
            raise StationarityTimeBudgetExceeded(
                f"KPSS computation exceeded the {time_budget_s}s wall-clock budget"
            )

    _check_time()
    y = [float(v) for v in values]
    mean = sum(y) / n
    u = [v - mean for v in y]
    partial = 0.0
    sum_squares = 0.0
    for i, v in enumerate(u):
        if deadline is not None and (i & 2047) == 0:
            _check_time()
        partial += v
        sum_squares += partial * partial
    if lags is None:
        lags = int(4.0 * (n / 100.0) ** 0.25)  # Newey-West 'auto' bandwidth
    lags = max(1, min(int(lags), n - 1))
    gamma0 = sum(v * v for v in u) / n
    lrv = gamma0
    for j in range(1, lags + 1):
        _check_time()
        w = 1.0 - j / (lags + 1.0)
        gamma_j = sum(u[i] * u[i - j] for i in range(j, n)) / n
        lrv += 2.0 * w * gamma_j
    if lrv <= 1e-12:
        return None
    eta = sum_squares / (n * n * lrv)
    return {
        "eta_stat": round(eta, 4),
        "newey_west_lags": lags,
        "critical_1pct": KPSS_CRITICAL_1PCT,
        "critical_5pct": KPSS_CRITICAL_5PCT,
        "critical_10pct": KPSS_CRITICAL_10PCT,
        "reject_stationarity_5pct": eta > KPSS_CRITICAL_5PCT,
    }


def stationarity_regime(
    adf: dict[str, Any] | None, kpss: dict[str, Any] | None
) -> str | None:
    """Joint ADF x KPSS 2x2 regime diagnosis (FPP3 section 8.7)."""
    if adf is None or kpss is None:
        return None
    adf_rejects_unit_root = bool(adf["reject_unit_root_5pct"])
    kpss_rejects_stationarity = bool(kpss["reject_stationarity_5pct"])
    if adf_rejects_unit_root and not kpss_rejects_stationarity:
        return "Stationary"
    if adf_rejects_unit_root and kpss_rejects_stationarity:
        return "Trend-stationary (detrend; do not difference)"
    if not adf_rejects_unit_root and kpss_rejects_stationarity:
        return "Unit-root (first-difference the series)"
    return "Inconclusive"
