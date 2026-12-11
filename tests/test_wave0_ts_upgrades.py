"""Wave 0 (TS batch) upgrades: forecast-benchmark fold-std + DLinear baseline, and
the supply-chain K&H/MAAPE refinements.

Item 1a — studio/forecast.py reports the per-horizon error standard deviation across
rolling origins alongside the mean (the M5 Accuracy winner selected the final model
on "mean(cvs, public score) and std(cvs, public score) (especially, focusing on std)").

Item 2 — a pure-numpy DLinear baseline (Zeng et al., AAAI 2023: moving-average trend
split + two least-squares maps) joins benchmark_forecast as a baseline row, pinned at
a lookback >= 2x the season length with the used lookback reported. Naive Repeat
already exists as `last_value` and is deliberately not duplicated: on Exchange-Rate
Repeat beat every LTSF Transformer by ~45%, so the random-walk fixture asserts Repeat
stays competitive.

Item 4 (supply-chain side) — Kostencko & Hyndman's (2006) diagonal refinement
("use SBA whenever CV^2 > 2 - (3/2)*ADI", ADI limit 4/3) is reported alongside the
primary Syntetos-Boylan classification (never reclassifying it), and the Croston/SBA
fit is scored with MAAPE (Kim & Kim 2016: mean arctan(|error|/|actual|)) — bounded in
[0, pi/2] and zero-division-proof, unlike MAPE which is undefined on zero demand.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pytest

from services.supply_chain_harness.harness import (
    _croston_fitted_series,
    _demand_pattern_stats,
    _maape,
)
from studio.datalake import DataLake
from studio.forecast import (
    DLINEAR,
    ForecastPlan,
    benchmark_forecast,
    dlinear_predictions,
    verify_forecast,
)


def _register(lake: DataLake, name: str, rows: list[dict]) -> None:
    lake.register_rows(name, rows)


def _plan(name: str, **overrides) -> ForecastPlan:
    settings = dict(
        snapshot={"dataset": name, "version": 1},
        time_column="date",
        value_column="demand",
        cadence_seconds=86400,
        season_steps=4,
        horizons=4,
        seasonal_mean_cycles=6,
    )
    settings.update(overrides)
    return ForecastPlan(**settings)


def test_benchmark_reports_nonzero_per_horizon_std_on_heterogeneous_origins(tmp_path) -> None:
    """Item 1a: per-horizon error std across rolling origins — nonzero when the
    origins are heterogeneous, zero when a method is uniformly exact."""
    lake = DataLake(tmp_path)
    start = datetime(2026, 1, 1)
    wave = [1, 3, 2] * 4  # perfect 3-step season, like the classic wave fixture
    rows = [
        {"date": (start + timedelta(hours=i)).isoformat(), "reading": wave[i % 3]} for i in range(12)
    ]
    _register(lake, "wave", rows)
    report = benchmark_forecast(
        lake,
        ForecastPlan(
            snapshot={"dataset": "wave", "version": 1},
            time_column="date",
            value_column="reading",
            cadence_seconds=3600,
            season_steps=3,
            horizons=4,
        ),
    )
    assert report["scored_window_count"] >= 2
    # seasonal_naive is exact on every origin: zero mean AND zero spread.
    for metric in report["metrics"]["seasonal_naive"]:
        assert metric["mae"] == 0.0
        assert metric["mae_std"] == 0.0
    # last_value (naive Repeat) errs differently per origin: nonzero std.
    assert any(metric["mae_std"] > 0.0 for metric in report["metrics"]["last_value"])
    for method, metrics in report["metrics"].items():
        assert len(metrics) == 4
        for metric in metrics:
            assert {"horizon", "count", "mae", "mae_std", "rmse"} <= set(metric)
    verify_forecast(lake, report)  # the std must replay bit-identically

    # A sparsely-strided benchmark still reports a zero (not None) std for an
    # exact method when its origins agree, and replays identically.
    lone = benchmark_forecast(
        lake,
        ForecastPlan(
            snapshot={"dataset": "wave", "version": 1},
            time_column="date",
            value_column="reading",
            cadence_seconds=3600,
            season_steps=3,
            horizons=4,
            stride_steps=6,
        ),
    )
    assert lone["scored_window_count"] >= 1
    assert lone["metrics"]["seasonal_naive"][0]["mae_std"] == 0.0
    verify_forecast(lake, lone)


def test_dlinear_is_a_benchmark_row_with_reported_lookback(tmp_path) -> None:
    """Item 2: benchmark_forecast output includes a dlinear row; the lookback is
    pinned at >= 2x the season length and reported in the output."""
    lake = DataLake(tmp_path)
    start = datetime(2026, 1, 1)
    rows = [
        {"date": (start + timedelta(days=i)).isoformat(), "demand": 10.0 + i + [0.0, 2.0, 4.0, 2.0][i % 4]}
        for i in range(36)
    ]
    _register(lake, "trendy", rows)
    report = benchmark_forecast(lake, _plan("trendy"))
    assert report["dlinear_lookback_steps"] == 8  # 2 x season_steps=4, history 24 supports it
    assert DLINEAR in report["metrics"]
    assert DLINEAR in report["windows"][0]["predictions"]
    assert len(report["metrics"][DLINEAR]) == 4
    assert all(isinstance(v, float) for v in report["windows"][0]["predictions"][DLINEAR])
    verify_forecast(lake, report)

    # A short history (one season only) honestly reports the reduced lookback.
    short = _plan("trendy", seasonal_mean_cycles=None, season_steps=4, horizons=4)
    short_report = benchmark_forecast(lake, short)
    assert short_report["dlinear_lookback_steps"] == 4  # history_steps = 4 < 2x4


def test_dlinear_beats_naive_repeat_on_trend_and_season(tmp_path) -> None:
    """Item 2 sanity: on a trend+seasonal series DLinear's MAE beats naive Repeat
(the Zeng et al. 2023 setting where DLinear beats LTSF Transformers by 20-50%)."""
    lake = DataLake(tmp_path)
    start = datetime(2026, 1, 1)
    season = [0.0, 2.0, 4.0, 2.0]
    rows = [
        {"date": (start + timedelta(days=i)).isoformat(), "demand": round(0.5 * i + season[i % 4] + 20.0, 4)}
        for i in range(36)
    ]
    _register(lake, "trend_seasonal", rows)
    report = benchmark_forecast(lake, _plan("trend_seasonal"))
    means = {
        method: sum(metric["mae"] for metric in report["metrics"][method]) / len(report["metrics"][method])
        for method in ("last_value", "seasonal_naive", "seasonal_mean", DLINEAR)
    }
    assert means[DLINEAR] < means["last_value"], (
        f"DLinear {means[DLINEAR]:.4f} must beat naive Repeat {means['last_value']:.4f} on trend+seasonal data"
    )
    assert means[DLINEAR] < means["seasonal_mean"]


def test_naive_repeat_stays_competitive_on_a_random_walk(tmp_path) -> None:
    """Item 2 documentation-by-assertion: on a random walk, naive Repeat
(`last_value`) is competitive with — here strictly better than — DLinear.

    Zeng et al. (AAAI 2023) found naive Repeat beats every LTSF Transformer on the
    Exchange-Rate benchmark by ~45%; a linear map cannot extract structure from a
    martingale, so the cheapest baseline must not be embarrassed by the fancier one.
    The walk is generated with the suite's deterministic LCG (no unseeded randomness).
    """
    lake = DataLake(tmp_path)
    start = datetime(2026, 1, 1)
    state = 42
    values = [100.0]
    for _ in range(23):
        state = (state * 1103515245 + 12345) % (2**31)
        values.append(round(values[-1] + 2.0 * ((state / 2**30) - 1.0), 6))
    rows = [
        {"date": (start + timedelta(days=i)).isoformat(), "demand": v} for i, v in enumerate(values)
    ]
    _register(lake, "random_walk", rows)
    report = benchmark_forecast(lake, _plan("random_walk", season_steps=2, seasonal_mean_cycles=4))
    means = {
        method: sum(metric["mae"] for metric in report["metrics"][method]) / len(report["metrics"][method])
        for method in ("last_value", DLINEAR)
    }
    assert means["last_value"] <= means[DLINEAR], (
        f"naive Repeat {means['last_value']:.4f} must stay competitive with DLinear {means[DLINEAR]:.4f} "
        "on a random walk"
    )


def test_dlinear_predictions_degenerate_history_never_fabricates() -> None:
    """Item 2 edge: a history shorter than lookback + horizons has no supervised
    pair; DLinear falls back to flat trend + repeated seasonal residual (finite)."""
    tiny = dlinear_predictions([1.0, 3.0, 2.0], season_steps=3, horizons=4)
    assert len(tiny) == 4
    assert all(math.isfinite(v) for v in tiny)
    # A constant series decomposes to trend == values, seasonal == 0 -> flat Repeat.
    flat = dlinear_predictions([5.0] * 12, season_steps=4, horizons=4)
    assert flat == [5.0, 5.0, 5.0, 5.0]


# ---------------------------------------------------------------------------
# Item 4 (supply-chain side): K&H refined rule alongside SBC + MAAPE
# ---------------------------------------------------------------------------


def test_maape_is_zero_division_proof_and_bounded() -> None:
    """Item 4b: MAAPE = mean(arctan(|error|/|actual|)) is finite on zero actuals
    where MAPE would be inf, bounded by pi/2."""
    actuals = [0.0, 0.0, 5.0, 0.0, 7.0, 0.0, 3.0, 0.0]
    forecasts = _croston_fitted_series(actuals)
    value = _maape(actuals, forecasts)
    assert math.isfinite(value)
    assert 0.0 <= value <= math.pi / 2
    # Perfect forecast on zeros contributes 0; a miss on a zero actual contributes pi/2.
    assert _maape([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert _maape([0.0], [4.0]) == pytest.approx(math.pi / 2)
    # MAPE on the same series would divide by zero on 5 of 8 periods.
    assert sum(1 for a in actuals if a == 0.0) == 5


def test_demand_pattern_stats_reports_kh_alongside_sbc() -> None:
    """Item 4a: the SBC label stays primary; the K&H diagonal verdict is additive.
    Existing fixtures (SPARE_VALVE_77) must not flip quadrants."""
    # SPARE_VALVE_77-shaped series: ADI=4.0, CV^2=0.375 -> intermittent, K&H: SBA.
    valve = _demand_pattern_stats([0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 7.0, 0.0])
    assert valve["demand_pattern"] == "intermittent"  # SBC primary, unchanged
    assert valve["adi_average_demand_interval"] == 4.0
    assert valve["nonzero_size_cv2"] == 0.375
    assert valve["kh_sba_recommended"] is True  # 0.375 > 2 - 1.5*4 = -4
    assert 0.0 <= valve["croston_sba_maape"] <= math.pi / 2
    assert math.isfinite(valve["croston_sba_maape"])

    # Smooth series (ADI < 1.32, CV^2 < 0.49): K&H says SBA not required.
    smooth = _demand_pattern_stats([10.0, 11.0, 10.5, 11.5, 10.2, 11.2, 10.8, 11.0])
    assert smooth["demand_pattern"] == "smooth"
    assert smooth["kh_sba_recommended"] is False

    # The 1.32 <= ADI < 4/3 disagreement hairline: 61 periods, 46 near-constant
    # demands -> ADI=1.3261, CV^2=0.0001; SBC says intermittent while the K&H
    # diagonal (threshold 2 - 1.5*1.3261 = 0.0109) says Croston suffices.
    band: list[float] = []
    zero_at = iter([3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59])
    next_zero = next(zero_at, None)
    size_idx = 0
    for i in range(61):
        if i == next_zero:
            band.append(0.0)
            next_zero = next(zero_at, None)
        else:
            band.append([1.0, 1.02][size_idx % 2])
            size_idx += 1
    stats = _demand_pattern_stats(band)
    assert stats["demand_pattern"] == "intermittent"  # never silently reclassified
    assert stats["adi_average_demand_interval"] == pytest.approx(1.3261)
    assert stats["kh_sba_recommended"] is False  # 0.0001 <= 0.0109

    # No-demand series: MAAPE 0, K&H False, label unchanged.
    dead = _demand_pattern_stats([0.0] * 6)
    assert dead["demand_pattern"] == "no_demand"
    assert dead["kh_sba_recommended"] is False
    assert dead["croston_sba_maape"] == 0.0


def test_croston_fitted_series_is_strictly_causal() -> None:
    """Item 4b plumbing: the fitted path used for MAAPE only uses past demand."""
    series = [0.0, 5.0, 0.0, 0.0, 7.0]
    fitted = _croston_fitted_series(series)
    assert fitted[0] == 0.0  # nothing observed before t=1
    # The state after the first demand (t=2: z=5, p=2) drives later periods.
    assert fitted[2] == 2.5
    assert all(math.isfinite(v) for v in fitted)
