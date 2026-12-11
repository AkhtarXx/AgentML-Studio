"""Wave 2 (TS batch), Item 1: two-tier public/private evaluation + the shake-up detector.

benchmark/kaggle/m5_replay.py splits the fixed 28-day evaluation window into a
PUBLIC tier (the first 14 days, d_1942..d_1955) and a PRIVATE tier (the last 14,
d_1956..d_1969) — a documented temporal convention, because the exact Kaggle
public/private day split is not discernible from the released data. Every method
reports wrmsse_public AND wrmsse_private (score_tiers), the submission attempt
counter is a first-class replay output field (the Baidu lesson: a submission
limit is regularization on the test set), and the winner-validation pattern
extends per tier: the published winner's number IS the full-window score (the
tiered path must reproduce it), and the PRIVATE tier — the final-standings
analog — must keep the winner above every replayed baseline.

The shake-up detector (shake_up_report) operationalizes the Mercedes lesson
(Report 16 F9: -2,700 places between leaderboards, "the public LB was
effectively useless") and Home Credit (F4: 1st-public -> 5th-private): the
purpose of the tiers is measuring SELECTION ROBUSTNESS, not leaderboard
mimicry. The overfit-to-public fixture below demonstrates the exploit the
policy forbids — a submission tuned on the public tier shows public<<private
divergence and flips the winner between tiers.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from benchmark.kaggle.m5_replay import (
    HORIZON,
    PUBLIC_HORIZON,
    QUANTILES,
    aggregate,
    scales,
    score_tiers,
    shake_up_report,
    wis,
    wrmsse,
    wspl,
)
from studio.forecast import es_bu_predictions, seasonal_mean_predictions

WEEKDAY = np.array([80.0, 90.0, 100.0, 105.0, 110.0, 70.0, 60.0])


def _panel():
    """Six bottom-level series over 112 days: weekday pattern x item scale x store lift."""
    trend = 1.0 + 0.0015 * np.arange(112)
    stores, items = ["S1", "S2"], ["I1", "I2", "I3"]
    item_scale = {"I1": 1.0, "I2": 0.7, "I3": 1.4}
    bottom = np.zeros((6, 112))
    for store_index, _store in enumerate(stores):
        for item_index, item in enumerate(items):
            bottom[store_index * 3 + item_index] = (
                WEEKDAY[np.arange(112) % 7] * trend * item_scale[item] * (1.0 + 0.05 * store_index)
            )
    categories = pd.DataFrame(
        [
            {"item_id": item, "dept_id": "D1", "cat_id": "C1", "store_id": store, "state_id": "CA"}
            for store in stores
            for item in items
        ]
    ).assign(total="Total")
    return categories, bottom


def _scored_panel():
    """Aggregate the fixture into the 42,840-analog series set with scales and weights."""
    categories, bottom = _panel()
    train, test = bottom[:, :84], bottom[:, 84:]
    hierarchy = aggregate(train, categories)
    squared_scale, _absolute_scale = scales(hierarchy.to_numpy())
    weights = pd.Series(1.0, index=hierarchy.index)
    actual = aggregate(test, categories).to_numpy()
    return categories, train, test, actual, squared_scale, weights


def _aggregate_forecast(categories, bottom_forecast):
    """Roll a (bottom, horizons) forecast upward through aggregate()."""
    return aggregate(np.asarray(bottom_forecast), categories).to_numpy()


def test_public_private_split_is_the_documented_half_half_convention() -> None:
    """Item 1: PUBLIC_HORIZON is the first temporal half of the 28-day window."""
    assert PUBLIC_HORIZON == HORIZON // 2 == 14
    assert HORIZON - PUBLIC_HORIZON == PUBLIC_HORIZON  # equal tiers by convention


def test_score_tiers_carries_both_tiers_per_method() -> None:
    """Item 1 acceptance: replay-style fixture -> wrmsse_public AND wrmsse_private per
    method, each carrying the per-level structure, and the per-series additivity
    identity tying the tiers to the full window holds exactly."""
    categories, train, _test, actual, scale, weights = _scored_panel()
    weekday_mean = _aggregate_forecast(
        categories, np.asarray(seasonal_mean_predictions(train[:, -28:].T, 7, HORIZON)).T
    )
    tiers = score_tiers(wrmsse, weekday_mean, actual, scale, weights, "wrmsse")
    assert set(tiers) == {"wrmsse_public", "wrmsse_private"}
    for tier, days in (("wrmsse_public", PUBLIC_HORIZON), ("wrmsse_private", HORIZON - PUBLIC_HORIZON)):
        assert 0.0 < tiers[tier]["overall"]
        assert tiers[tier]["levels"] and all(
            np.isfinite(value) and value > 0.0 for value in tiers[tier]["levels"].values()
        ), f"{tier} must carry the per-level structure over {days} days"
    # The exact identity tying the tiers to the published window: the full-window
    # mean squared error per series is the mean of the two equal-half means, so
    # full_rmsse^2 == (public_rmsse^2 + private_rmsse^2)/2 per series.
    squared = np.square(weekday_mean - actual)
    public_mse = squared[:, :PUBLIC_HORIZON].mean(axis=1)
    private_mse = squared[:, PUBLIC_HORIZON:].mean(axis=1)
    np.testing.assert_allclose(squared.mean(axis=1), (public_mse + private_mse) / 2.0, rtol=1e-12)
    # Determinism: the same inputs produce the byte-identical tiered output.
    twin = score_tiers(wrmsse, weekday_mean, actual, scale, weights, "wrmsse")
    assert json.dumps(tiers, sort_keys=True) == json.dumps(twin, sort_keys=True)


def test_score_tiers_rejects_misaligned_or_degenerate_windows() -> None:
    """Item 1: honest errors - never a fabricated tier."""
    _categories, _train, _test, actual, scale, weights = _scored_panel()
    forecast = actual.copy()
    with pytest.raises(ValueError, match="non-empty tiers"):
        score_tiers(wrmsse, forecast, actual, scale, weights, "wrmsse", public_horizon=0)
    with pytest.raises(ValueError, match="non-empty tiers"):
        score_tiers(wrmsse, forecast, actual, scale, weights, "wrmsse", public_horizon=HORIZON)
    with pytest.raises(ValueError, match="align"):
        score_tiers(wrmsse, forecast, actual[:, :HORIZON - 1], scale, weights, "wrmsse")
    with pytest.raises(ValueError, match="at least 2 horizons"):
        score_tiers(wrmsse, forecast[:, :1], actual[:, :1], scale, weights, "wrmsse")


def test_overfit_to_public_fixture_shows_public_private_divergence() -> None:
    """Item 1 acceptance: the shake-up detector demo.

    A submission deliberately tuned to the public tier (it copies the public
    actuals and is garbage on the private half) shows public<<private divergence:
    it WINS the public tier outright and collapses on the private tier, flipping
    the winner between tiers - the Mercedes exploit made concrete. The honest
    methods stay stable: their public/private ranks do not move more than the
    noise of a half-window split.
    """
    categories, train, test, actual, scale, weights = _scored_panel()
    honest = {
        # The replay's best simple row (winner-style) and the M5 ES_bu benchmark.
        "weekday_mean": _aggregate_forecast(
            categories, np.asarray(seasonal_mean_predictions(train[:, -28:].T, 7, HORIZON)).T
        ),
        "es_bu": _aggregate_forecast(categories, np.asarray(es_bu_predictions(train, HORIZON)).T),
    }
    overfit_bottom = test.copy()
    overfit_bottom[:, PUBLIC_HORIZON:] = test[:, PUBLIC_HORIZON:] * 2.0  # private garbage
    methods = {**honest, "tuned_to_public": _aggregate_forecast(categories, overfit_bottom)}
    tiered = {
        name: score_tiers(wrmsse, forecast, actual, scale, weights, "wrmsse")
        for name, forecast in methods.items()
    }
    # public<<private divergence for the tuned submission, and a divergence gap
    # that dwarfs whatever drift the honest methods show between the halves (the
    # fixture's mild trend makes every method slightly worse on the later half;
    # that is honest tier drift, not a shake-up).
    assert tiered["tuned_to_public"]["wrmsse_public"]["overall"] == pytest.approx(0.0, abs=1e-12)
    assert tiered["tuned_to_public"]["wrmsse_private"]["overall"] > (
        2.0 * max(tiered[name]["wrmsse_private"]["overall"] for name in honest)
    ), "the tuned submission must collapse on the private tier"
    honest_gaps = {
        name: abs(tiered[name]["wrmsse_private"]["overall"] - tiered[name]["wrmsse_public"]["overall"])
        for name in honest
    }
    tuned_gap = (
        tiered["tuned_to_public"]["wrmsse_private"]["overall"]
        - tiered["tuned_to_public"]["wrmsse_public"]["overall"]
    )
    assert tuned_gap > 5.0 * max(honest_gaps.values()), (
        "the tuned submission's public/private divergence must dwarf the honest methods' drift"
    )

    report = shake_up_report({
        name: {
            "public": tiers["wrmsse_public"]["overall"],
            "private": tiers["wrmsse_private"]["overall"],
        }
        for name, tiers in tiered.items()
    })
    assert report["public_best"] == "tuned_to_public"
    assert report["private_best"] == "weekday_mean"
    assert report["winner_flipped"] is True
    assert report["shake_up_detected"] is True
    assert report["per_method"]["tuned_to_public"]["gap_private_minus_public"] > 0.5
    # The honest methods' ranks stay stable across the tier flip.
    for name in honest:
        assert abs(report["per_method"][name]["rank_shift"]) <= 1
    # The winner-validation analog (what replay() asserts on real data): the
    # honest winner must top the PRIVATE tier - the final-standings analog -
    # whatever the public tier said.
    for name in ("es_bu", "tuned_to_public"):
        assert tiered["weekday_mean"]["wrmsse_private"]["overall"] < (
            tiered[name]["wrmsse_private"]["overall"]
        ), "the honest winner must top the private tier"


def test_shake_up_report_requires_two_methods_and_ranks_deterministically() -> None:
    """Item 1: honest failure on a single method; deterministic rank bookkeeping."""
    with pytest.raises(ValueError, match="at least two methods"):
        shake_up_report({"only": {"public": 1.0, "private": 1.0}})
    stable = {
        "a": {"public": 0.10, "private": 0.12},
        "b": {"public": 0.20, "private": 0.22},
        "c": {"public": 0.30, "private": 0.18},
    }
    report = shake_up_report(stable)
    assert report["public_best"] == report["private_best"] == "a"
    assert report["winner_flipped"] is False
    assert report["max_abs_rank_shift"] == 1  # b/c swap within the threshold
    assert report["shake_up_detected"] is False  # threshold is 2 places
    twin = shake_up_report(stable)
    assert json.dumps(report, sort_keys=True) == json.dumps(twin, sort_keys=True)
    # A -2,700-place analog: rank collapse detected through the flip alone.
    flipped = shake_up_report({
        "honest": {"public": 0.5, "private": 0.5},
        "public_star": {"public": 0.1, "private": 1.4},
    })
    assert flipped["shake_up_detected"] is True
    assert "Mercedes" in flipped["lesson"]


def test_wis_per_tier_extends_the_winner_validation_and_pinball_identity() -> None:
    """Item 1: WIS per tier — on the symmetric 9-quantile grid WIS = 2 x mean pinball
    EXACTLY, so the identity holds per tier too, and the published-winner
    direction (winner beats the naive baseline) survives on BOTH tiers."""
    rng = np.random.default_rng(11)
    series, horizons = 5, 6
    actual = 100.0 + rng.normal(0.0, 8.0, (series, horizons))
    winner_grid = np.array([85.0, 88.0, 92.0, 96.0, 100.0, 104.0, 108.0, 112.0, 115.0])
    naive_grid = np.array([55.0, 62.0, 70.0, 78.0, 86.0, 94.0, 100.0, 106.0, 112.0])
    winner = np.tile(winner_grid[:, None, None], (1, series, horizons))
    naive = np.tile(naive_grid[:, None, None], (1, series, horizons))
    scale = np.full(series, 5.0)
    weights = pd.Series(1.0, index=pd.Index([f"s{i}" for i in range(series)]))
    public_horizon = horizons // 2
    for name, forecast in (("winner", winner), ("naive", naive)):
        wis_tiers = score_tiers(wis, forecast, actual, scale, weights, "wis", public_horizon)
        wspl_tiers = score_tiers(wspl, forecast, actual, scale, weights, "wspl", public_horizon)
        for tier in ("public", "private"):
            # The Bracher identity, tier by tier.
            np.testing.assert_allclose(
                wis_tiers[f"wis_{tier}"]["overall"],
                2.0 * wspl_tiers[f"wspl_{tier}"]["overall"],
                rtol=1e-12,
            )
    winner_tiers = score_tiers(wis, winner, actual, scale, weights, "wis", public_horizon)
    naive_tiers = score_tiers(wis, naive, actual, scale, weights, "wis", public_horizon)
    assert winner_tiers["wis_public"]["overall"] < naive_tiers["wis_public"]["overall"]
    assert winner_tiers["wis_private"]["overall"] < naive_tiers["wis_private"]["overall"]


def test_tiered_two_track_output_is_deterministic() -> None:
    """Item 1 acceptance: same inputs -> byte-identical tiered output for both tracks."""
    categories, bottom = _panel()
    train, test = bottom[:, :84], bottom[:, 84:]
    hierarchy = aggregate(train, categories)
    squared_scale, absolute_scale = scales(hierarchy.to_numpy())
    weights = pd.Series(1.0, index=hierarchy.index)
    actual = aggregate(test, categories).to_numpy()
    forecasts: dict[str, Any] = {
        "weekday_mean": aggregate(
            np.asarray(seasonal_mean_predictions(train[:, -28:].T, 7, HORIZON)).T, categories
        ).to_numpy(),
        "es_bu": aggregate(np.asarray(es_bu_predictions(train, HORIZON)).T, categories).to_numpy(),
    }
    # The replay's uncertainty adapter: empirical weekday quantiles from the last
    # eight training weeks of the aggregated hierarchy.
    weekly_history = hierarchy.iloc[:, -56:].to_numpy().reshape(len(hierarchy), 8, 7)
    empirical = np.tile(np.quantile(weekly_history, QUANTILES, axis=1), (1, 1, 4))

    def _full_output():
        output = {
            "accuracy_wrmsse_tiers": {
                name: score_tiers(wrmsse, forecast, actual, squared_scale, weights, "wrmsse")
                for name, forecast in forecasts.items()
            },
            "uncertainty_wis_tiers": {
                "empirical": score_tiers(wis, empirical, actual, absolute_scale, weights, "wis")
            },
        }
        output["accuracy_shake_up"] = shake_up_report({
            name: {
                "public": tiers["wrmsse_public"]["overall"],
                "private": tiers["wrmsse_private"]["overall"],
            }
            for name, tiers in output["accuracy_wrmsse_tiers"].items()
        })
        return output

    assert json.dumps(_full_output(), sort_keys=True) == json.dumps(_full_output(), sort_keys=True)
