"""Replayable fixed-cadence forecast benchmarks on registered snapshots."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import timedelta
from statistics import mean, pstdev
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.profiler import parse_dirty_numeric
from libs.harness_core.training_split import normalize_timestamp
from studio.datalake import DataLake
from studio.lineage import canonical_json, content_hash
from studio.relational import Snapshot, read_snapshot


Name = Annotated[str, Field(min_length=1)]
METHODS = ("last_value", "seasonal_naive")
SEASONAL_MEAN = "seasonal_mean"
DLINEAR = "dlinear"

# Wave 1 (TS batch): the exponential-smoothing benchmark family. M4's benchmark
# "Comb" is the arithmetic mean of SES, Holt and Damped-trend forecasts, and only
# combination methods (Comb25/Comb50-style) beat it in that competition (Makridakis,
# Spiliotis & Assimakopoulos 2020, the M4 competition). In M5, the bottom-level
# exponential-smoothing benchmark ES_bu was beaten by only 7.5% of the 5,507
# participating Accuracy teams (92.5% failed) — the bar every declared model must
# clear before it is credited (see TS_GATE_10 in the timeseries harness). The
# smoothing constants below are FIXED, not optimized per series: the M4 benchmark
# optimized them, but the fixed variants stay hand-checkable on a fixture and
# bit-identical across runs (documented simplification, never a fabricated fit).
SES = "ses"
HOLT = "holt"
DAMPED = "damped"
COMB = "comb"
ES_BU = "es_bu"
_SES_ALPHA = 0.3
_HOLT_ALPHA = 0.3
_HOLT_BETA = 0.1
_DAMPED_PHI = 0.98

# DLinear lookback is pinned at >= 2x the season length (Zeng et al., AAAI 2023 use a
# fixed lookback window; two full seasons is the shortest window over which a
# moving-average trend split can still separate trend from seasonality). The lookback
# actually used is reported in the benchmark output (`dlinear_lookback_steps`).
_DLINEAR_MIN_LOOKBACK_SEASONS = 2


def baseline_predictions(season, horizons):
    """Project the final observation and final complete season."""
    return {
        "last_value": [season[-1]] * horizons,
        "seasonal_naive": [season[step % len(season)] for step in range(horizons)],
    }


def seasonal_mean_predictions(history, season_steps, horizons):
    """Average each seasonal position over complete cycles, oldest to newest."""
    values = np.asarray(history, dtype=np.float64)
    if len(values) < season_steps or len(values) % season_steps:
        raise ValueError("seasonal mean requires complete seasonal cycles")
    cycles = values.reshape((-1, season_steps, *values.shape[1:]))
    if values.ndim == 1:
        seasonal = [mean(cycles[:, step].tolist()) for step in range(season_steps)]
    else:
        seasonal = cycles.mean(axis=0)
    return [seasonal[step % season_steps] for step in range(horizons)]


def ses_predictions(history, horizons, alpha=_SES_ALPHA):
    """Simple exponential smoothing (fixed alpha): flat forecast of the final level.

    The standard SES level recursion (Hyndman & Athanasopoulos, fpp, "simple
    exponential smoothing"): ``l_t = alpha*y_t + (1-alpha)*l_{t-1}`` initialized at
    ``l_0 = y_0`` (statsmodels' SimpleExpSmoothing initialization), forecasting a
    flat level. Zeros are smoothed like any other observation — never masked — and
    a single-observation history honestly falls back to that value; an empty
    history is rejected rather than fabricated.
    """
    values = np.asarray(history, dtype=np.float64)
    if values.ndim != 1 or values.size < 1:
        raise ValueError("simple exponential smoothing requires a non-empty 1-D history")
    level = float(values[0])
    for value in values[1:]:
        level = alpha * float(value) + (1.0 - alpha) * level
    return [level] * horizons


def holt_predictions(history, horizons, alpha=_HOLT_ALPHA, beta=_HOLT_BETA):
    """Holt's linear-trend method (fixed alpha, beta): level + slope recursions.

    ``l_t = alpha*y_t + (1-alpha)*(l_{t-1} + b_{t-1})`` and
    ``b_t = beta*(l_t - l_{t-1}) + (1-beta)*b_{t-1}``, initialized at
    ``l_0 = y_0, b_0 = y_1 - y_0`` (statsmodels' Holt initialization); the
    h-step forecast is ``l + h*b``. A history shorter than two observations cannot
    seed a slope and honestly falls back to the flat SES level (documented, never
    fabricated).
    """
    values = np.asarray(history, dtype=np.float64)
    if values.ndim != 1 or values.size < 1:
        raise ValueError("Holt's method requires a non-empty 1-D history")
    if values.size < 2:
        return [float(values[0])] * horizons
    level = float(values[0])
    slope = float(values[1] - values[0])
    for value in values[1:]:
        previous = level
        level = alpha * float(value) + (1.0 - alpha) * (level + slope)
        slope = beta * (level - previous) + (1.0 - beta) * slope
    return [level + (step + 1) * slope for step in range(horizons)]


def damped_predictions(history, horizons, alpha=_HOLT_ALPHA, beta=_HOLT_BETA, phi=_DAMPED_PHI):
    """Damped-trend smoothing (fixed alpha, beta, phi=0.98): Holt with a decaying slope.

    ``l_t = alpha*y_t + (1-alpha)*(l_{t-1} + phi*b_{t-1})`` and
    ``b_t = beta*(l_t - l_{t-1}) + (1-beta)*phi*b_{t-1}``; the h-step forecast is
    ``l + b*(phi + phi^2 + ... + phi^h)``. Damped trend is the M3/M4-competitions'
    most robust simple trend method (fpp: typical damping parameters lie in
    0.80-0.98, pinned at 0.98 here) — it extrapolates a trend without Holt's
    linear blow-up. Short-history fallback as in ``holt_predictions``.
    """
    values = np.asarray(history, dtype=np.float64)
    if values.ndim != 1 or values.size < 1:
        raise ValueError("damped-trend smoothing requires a non-empty 1-D history")
    if values.size < 2:
        return [float(values[0])] * horizons
    level = float(values[0])
    slope = float(values[1] - values[0])
    for value in values[1:]:
        previous = level
        level = alpha * float(value) + (1.0 - alpha) * (level + phi * slope)
        slope = beta * (level - previous) + (1.0 - beta) * phi * slope
    forecasts = []
    cumulative = 0.0
    power = phi
    for _ in range(horizons):
        cumulative += power  # phi + phi^2 + ... + phi^h
        power *= phi
        forecasts.append(level + cumulative * slope)
    return forecasts


def es_bu_predictions(history, horizons, alpha=_SES_ALPHA):
    """M5's ES_bu building block: SES levels over a bottom-level (series, steps) matrix.

    Fits the SES level recursion independently per bottom-level series (vectorized
    across the series axis) and returns one ``(series,)`` level vector per horizon
    step — a flat forecast per series — matching ``baseline_predictions``'
    list-of-column-vectors convention so ``benchmark/kaggle/m5_replay.aggregate()``
    can roll the bottom-level forecasts upward (ES_bu = Exponential Smoothing,
    Bottom-Up). Zeros (pre-launch items, stockouts) are smoothed like any other
    observation — ES_bu never masks them. The matrix is consumed column by column
    so a float32 archive is never materialized twice in float64.
    """
    values = np.asarray(history)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("ES_bu requires a (series, steps) bottom-level history matrix")
    levels = values[:, 0].astype(np.float64)
    for step in range(1, values.shape[1]):
        levels = alpha * values[:, step].astype(np.float64) + (1.0 - alpha) * levels
    return [levels] * horizons


def _centered_moving_average(values, kernel):
    """Edge-padded centered moving average — DLinear's trend extractor."""
    series = np.asarray(values, dtype=np.float64)
    if kernel <= 1 or series.size <= 1:
        return series.copy()
    half = kernel // 2
    padded = np.concatenate(([series[0]] * half, series, [series[-1]] * half))
    weights = np.ones(2 * half + 1) / (2 * half + 1)
    return np.convolve(padded, weights, mode="valid")


def dlinear_predictions(history, season_steps, horizons):
    """DLinear baseline (Zeng et al., AAAI 2023): trend split + two least-squares maps.

    Decomposes the history into a centered-moving-average trend and a seasonal
    residual, then fits one least-squares linear map per component from the lookback
    window to the horizon (the paper's ``Linear_trend`` + ``Linear_seasonal``, solved
    in closed form via a joint stacked design instead of gradient descent). The
    lookback is pinned at ``2 * season_steps`` whenever the history supports it; the
    caller reports the lookback actually used. DLinear beat LTSF Transformers by
    20-50% on standard long-horizon benchmarks, while naive Repeat (this module's
    ``last_value``) beat them all on Exchange-Rate — both belong in a benchmark table.
    """
    values = np.asarray(history, dtype=np.float64)
    lookback = min(len(values), _DLINEAR_MIN_LOOKBACK_SEASONS * season_steps)
    trend = _centered_moving_average(values, season_steps)
    seasonal = values - trend
    trend_inputs: list[np.ndarray] = []
    seasonal_inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for start in range(lookback, len(values) - horizons + 1):
        trend_inputs.append(trend[start - lookback:start])
        seasonal_inputs.append(seasonal[start - lookback:start])
        targets.append(values[start:start + horizons])
    if targets:
        design = np.concatenate([np.asarray(trend_inputs), np.asarray(seasonal_inputs)], axis=1)
        weights = np.linalg.lstsq(design, np.asarray(targets), rcond=None)[0]
        last_window = np.concatenate([trend[-lookback:], seasonal[-lookback:]])
        predictions = last_window @ weights
        if np.isfinite(predictions).all():
            return [float(value) for value in predictions]
    # Degenerate window (lookback + horizons >= history length): no supervised pair
    # can be formed inside the history. Extend the final trend flat and repeat the
    # last seasonal pattern instead of fabricating training data.
    seasonal_tail = seasonal[-season_steps:] if len(seasonal) else np.asarray([0.0])
    return [
        float(trend[-1] + seasonal_tail[step % len(seasonal_tail)])
        for step in range(horizons)
    ]


class ForecastPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snapshot: Snapshot
    time_column: Name
    value_column: Name
    entity_column: Name | None = None
    cadence_seconds: int = Field(gt=0, le=31_557_600, strict=True)
    season_steps: int = Field(ge=2, le=1000, strict=True)
    horizons: int = Field(ge=1, le=256, strict=True)
    stride_steps: int = Field(default=1, ge=1, strict=True)
    max_windows: int = Field(default=1000, ge=1, le=10000, strict=True)
    seasonal_mean_cycles: int | None = Field(default=None, ge=2, le=52, strict=True)
    selection_cutoff: str | None = None


def _series(rows, plan):
    groups = defaultdict(dict)
    columns = [plan.time_column, plan.value_column]
    if plan.entity_column is not None:
        columns.append(plan.entity_column)
    if len(set(columns)) != len(columns) or not set(columns).issubset(rows[0]):
        raise ValueError("forecast time, value and optional entity must be distinct snapshot columns")
    for index, row in enumerate(rows):
        time = normalize_timestamp(row.get(plan.time_column))
        group = row.get(plan.entity_column) if plan.entity_column else ""
        if time is None or group is None or (plan.entity_column and not group.strip()):
            raise ValueError(f"forecast row {index} has an invalid time or entity key")
        if time in groups[group]:
            raise ValueError(f"forecast row {index} duplicates an entity and time")
        groups[group][time] = parse_dirty_numeric(row.get(plan.value_column))
    return groups


def _grid(series, cadence):
    start = min(series)
    grid = {}
    for time, value in series.items():
        index, remainder = divmod(time - start, cadence)
        if remainder:
            raise ValueError("observations are off the declared fixed cadence")
        grid[index] = value
    return start, grid


def _errors(windows, plan, methods):
    metrics = {}
    for method in methods:
        metrics[method] = []
        for position in range(plan.horizons):
            errors = [abs(window["actual"][position] - window["predictions"][method][position]) for window in windows]
            if any(not math.isfinite(error) for error in errors):
                raise ValueError("forecast errors exceed the supported numeric range")
            scale = max(errors, default=0.0) or 1.
            metrics[method].append({
                "horizon": position + 1, "count": len(errors),
                "mae": mean(errors) if errors else None,
                # Per-horizon error spread across the rolling origins: the M5 Accuracy
                # winner selected the final model on "mean(cvs, public score) and
                # std(cvs, public score) (especially, focusing on std)" — the std is a
                # decision metric, not decoration.
                "mae_std": pstdev(errors) if errors else None,
                "rmse": math.sqrt(mean((value / scale) ** 2 for value in errors)) * scale if errors else None,
            })
    return metrics


def _select(windows, plan, methods, cutoff):
    validation = []
    holdout = []
    for window in windows:
        if normalize_timestamp(window["last_target_time"]) <= cutoff:
            validation.append(window)
        elif normalize_timestamp(window["origin"]) >= cutoff:
            holdout.append(window)
    validation_metrics = _errors(validation, plan, methods)
    losses = {
        method: mean(metric["mae"] for metric in validation_metrics[method])
        for method in methods
    } if validation else {}
    selected = min(losses, key=losses.get) if losses else None
    return {
        "metric": "mae",
        "validation_mae": losses,
        "selected_method": selected,
        "validation_windows": len(validation),
        "holdout_windows": len(holdout),
        "crossing_windows": len(windows) - len(validation) - len(holdout),
        "holdout_metrics": _errors(holdout, plan, methods),
    }


def benchmark_forecast(lake: DataLake, plan: ForecastPlan) -> dict:
    """Compare baselines on identical origins and future observation windows."""
    cutoff = normalize_timestamp(plan.selection_cutoff)
    if plan.selection_cutoff is not None and cutoff is None:
        raise ValueError("forecast selection cutoff must be a valid ISO date or timestamp")
    rows = read_snapshot(lake, plan.snapshot)
    cadence = timedelta(seconds=plan.cadence_seconds)
    windows = []
    skipped = []
    stats = Counter()
    origins_seen = 0
    history_steps = plan.season_steps * (plan.seasonal_mean_cycles or 1)
    # DLinear runs last so the classic methods keep selection tie-break priority.
    # Wave 1: the exponential-smoothing family (SES / Holt / Damped and the M4
    # benchmark "Comb" = arithmetic mean of the three) joins between the seasonal
    # family and DLinear — classic methods keep tie-break priority over both.
    methods = (
        (*METHODS, SEASONAL_MEAN, SES, HOLT, DAMPED, COMB, DLINEAR)
        if plan.seasonal_mean_cycles
        else (*METHODS, SES, HOLT, DAMPED, COMB, DLINEAR)
    )
    dlinear_lookback = min(history_steps, _DLINEAR_MIN_LOOKBACK_SEASONS * plan.season_steps)
    for entity, series in sorted(_series(rows, plan).items()):
        start, grid = _grid(series, cadence)
        origins = range(history_steps - 1, max(grid) - plan.horizons + 1, plan.stride_steps)
        origins_seen += len(origins)
        if origins_seen > plan.max_windows:
            raise ValueError("forecast origin count exceeds max_windows; increase the stride or limit the input")
        for origin in origins:
            history_indices = range(origin - history_steps + 1, origin + 1)
            history = [grid.get(i) for i in history_indices]
            future = [grid.get(origin + step) for step in range(1, plan.horizons + 1)]
            origin_time = (start + cadence * origin).isoformat()
            if None in history:
                reason = "incomplete_history"
            elif None in future:
                reason = "incomplete_actuals"
            else:
                predictions = baseline_predictions(history[-plan.season_steps:], plan.horizons)
                if plan.seasonal_mean_cycles:
                    predictions[SEASONAL_MEAN] = seasonal_mean_predictions(history, plan.season_steps, plan.horizons)
                ses = ses_predictions(history, plan.horizons)
                holt = holt_predictions(history, plan.horizons)
                damped = damped_predictions(history, plan.horizons)
                predictions[SES] = ses
                predictions[HOLT] = holt
                predictions[DAMPED] = damped
                # M4's benchmark "Comb": arithmetic mean of SES, Holt and Damped.
                predictions[COMB] = [
                    (a + b + c) / 3.0 for a, b, c in zip(ses, holt, damped)
                ]
                predictions[DLINEAR] = dlinear_predictions(history, plan.season_steps, plan.horizons)
                windows.append({
                    "entity": entity or None, "origin": origin_time,
                    "history_start": (start + cadence * history_indices.start).isoformat(),
                    "last_target_time": (start + cadence * (origin + plan.horizons)).isoformat(),
                    "actual": future,
                    "predictions": predictions,
                })
                continue
            stats[reason] += 1
            skipped.append({"entity": entity or None, "origin": origin_time, "reason": reason})
    optional_fields = {"seasonal_mean_cycles", "selection_cutoff"}
    report = {
        "schema_version": 1,
        "plan": plan.model_dump(mode="json", exclude={name for name in optional_fields if getattr(plan, name) is None}),
        "source_hash": content_hash(rows, list(rows[0])),
        "status": "scored" if windows else "insufficient_support",
        "candidate_window_count": origins_seen, "scored_window_count": len(windows),
        "skipped_windows": dict(stats), "skipped_origins": skipped,
        "metrics": _errors(windows, plan, methods),
        "dlinear_lookback_steps": dlinear_lookback,
        "windows": windows,
    }
    if cutoff is not None:
        report["selection"] = _select(windows, plan, methods, cutoff)
    return report


def verify_forecast(lake: DataLake, artifact: dict) -> None:
    """Recompute the paired windows and errors from a saved benchmark."""
    expected = benchmark_forecast(lake, ForecastPlan.model_validate(artifact["plan"]))
    if canonical_json(expected) != canonical_json(artifact):
        raise ValueError("forecast artifact differs from the replayed benchmark or source snapshot")
