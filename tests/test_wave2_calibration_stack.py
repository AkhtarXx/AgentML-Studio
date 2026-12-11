"""Wave 2 health batch — Item 1: the Van Calster 2019 / TRIPOD+AI calibration stack.

Evidence anchors (R1 ML-evaluation review, item 4; Report 14 F7/F9/F10,
[VERIFIED]):
- Van Calster et al., BMC Medicine 2019;17:230 ("Calibration: the Achilles
  heel of predictive analytics") minimums: report calibration-in-the-large
  (intercept / O/E), a flexible calibration curve, and the calibration slope
  alongside discrimination - and respect the event floors: >=100 events AND
  >=100 non-events before slope/intercept estimates are meaningful,
  >=200/200 for flexible curves (the external-validation rules of thumb,
  Collins et al. 2016 / the BMJ-Evaluation part-3 teaching set).
- The healthcare gate previously fired its slope screen at n>=8 with >=3/3
  classes - far below where a slope estimate means anything - so the floor
  ships as REPORTING suppression with named reasons, never as a loosening of
  the small-n miscalibration screen (regression-tested here).
- Temperature scaling (Guo et al. 2017) is deliberately absent: it is the
  single-parameter Platt recalibration for NEURAL logits, and this platform
  has no neural families (naive/linear/logistic + optional LightGBM); for
  those, Platt/isotonic and the slope/intercept recalibration audited here
  are the applicable family (see the _calibration_metrics docstring).
"""

from __future__ import annotations

import math
import random
from typing import Any

import pytest

from services.healthcare_harness.harness import HealthcareHarness


def _expit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _cohort_rows(
    probs: list[float], outcomes: list[float], outcome_col: str = "readmission_30d"
) -> list[dict[str, Any]]:
    """Row-shaped scored validation cohort: patient id + score + binary outcome."""
    return [
        {"patient_id": f"PT-{i:05d}", "readmission_prob": round(p, 6),
         outcome_col: int(y)}
        for i, (p, y) in enumerate(zip(probs, outcomes))
    ]


def _calibrated_500(seed: str = "calib_250_a") -> tuple[list[float], list[float]]:
    """500-row calibrated cohort (seeded Bernoulli(p)): ~250 events / ~250 non-events."""
    rng = random.Random(seed)
    probs: list[float] = []
    ys: list[float] = []
    for _ in range(500):
        lp = rng.gauss(0.0, 1.6)
        p = _expit(lp)
        probs.append(p)
        ys.append(1.0 if rng.random() < p else 0.0)
    return probs, ys


def _overconfident_500(seed: str = "oc_a") -> tuple[list[float], list[float]]:
    """Overconfident cohort: scores exaggerate + inflate the true latent risk.

    p = expit(1.5*lp + 0.8) while the outcome follows expit(lp): the model claims
    more risk than reality everywhere -> O/E < 1 (CI excludes 1), slope < 1, and
    the flexible curve sits below the diagonal.
    """
    rng = random.Random(seed)
    probs: list[float] = []
    ys: list[float] = []
    for _ in range(500):
        lp = rng.gauss(0.0, 1.6)
        probs.append(_expit(1.5 * lp + 0.8))
        ys.append(1.0 if rng.random() < _expit(lp) else 0.0)
    return probs, ys


# ---------------------------------------------------------------------------
# Event floors: 50/50 suppresses slope reporting + the flexible curve
# ---------------------------------------------------------------------------

def test_floor_50_50_suppresses_slope_reporting_and_curve() -> None:
    """50 events / 50 non-events: below both floors -> named suppression reasons."""
    probs = [0.2 + 0.6 * ((i % 50) / 49.0) for i in range(100)]
    outcomes = [1.0 if i % 2 == 0 else 0.0 for i in range(100)]
    cal = HealthcareHarness._calibration_metrics(probs, outcomes)

    assert cal["n_positive"] == 50 and cal["n_negative"] == 50
    # (c) slope/intercept: still returned as a descriptive estimate (it keeps
    # driving the pre-existing small-n miscalibration screen - no loosening),
    # but flagged descriptive-only with a NAMED event-floor reason.
    assert cal["calibration_slope_event_floor_met"] is False
    assert cal["calibration_slope_reporting"] == "descriptive_only_below_event_floor"
    assert cal["calibration_slope"] is not None  # descriptive value, not None
    reason = cal["calibration_slope_event_floor_reason"]
    assert reason is not None and "100/100" in reason and "descriptive only" in reason
    assert "Van Calster" in reason
    # (b) flexible curve: suppressed outright below 200/200 with a named reason.
    assert cal["calibration_curve"] is None
    assert cal["calibration_curve_reporting"] == "suppressed_below_event_floor"
    curve_reason = cal["calibration_curve_event_floor_reason"]
    assert curve_reason is not None and "200/200" in curve_reason and "suppressed" in curve_reason
    assert "50 events / 50 non-events" in curve_reason
    # (a) O/E is still computed with its CI at any event count.
    assert cal["observed_expected_ratio"] is not None
    assert cal["observed_expected_ci_low"] is not None
    assert cal["observed_expected_ci_high"] is not None


def test_over_250_250_reports_validated_slope_and_flexible_curve() -> None:
    """>=200/200 event floor met: curve reported with pointwise Wilson CIs."""
    probs, outcomes = _calibrated_500()
    cal = HealthcareHarness._calibration_metrics(probs, outcomes)

    # Seeded construction: 253 events / 247 non-events - the "250/250" class
    # of fixture, comfortably above the 200/200 flexible-curve floor.
    assert cal["n_positive"] == 253 and cal["n_negative"] == 247
    assert cal["calibration_slope_event_floor_met"] is True
    assert cal["calibration_slope_reporting"] == "validated_estimate"
    assert cal["calibration_slope_event_floor_reason"] is None
    assert cal["calibration_slope_se"] is not None and cal["calibration_slope_se"] > 0.0

    assert cal["calibration_curve_event_floor_met"] is True
    assert cal["calibration_curve_reporting"] == "reported_with_pointwise_cis"
    curve = cal["calibration_curve"]
    assert curve is not None and len(curve) == 10
    assert sum(pt["n"] for pt in curve) == 500
    assert [pt["mean_predicted"] for pt in curve] == sorted(pt["mean_predicted"] for pt in curve)
    for pt in curve:
        assert pt["ci_low"] <= pt["observed_rate"] <= pt["ci_high"]
        assert 0.0 <= pt["ci_low"] and pt["ci_high"] <= 1.0
        assert pt["n"] >= 40  # >=200/200 floor keeps every decile populated

    # A calibrated cohort: O/E ~ 1 with the CI covering 1, no miscalibration reasons.
    assert 0.8 <= cal["observed_expected_ratio"] <= 1.25
    assert cal["observed_expected_ci_low"] <= 1.0 <= cal["observed_expected_ci_high"]
    assert cal["miscalibration_reasons"] == []


def test_overconfident_cohort_shows_in_oe_slope_and_curve() -> None:
    """The overconfidence is visible in all three Van Calster minimums."""
    probs, outcomes = _overconfident_500()
    cal = HealthcareHarness._calibration_metrics(probs, outcomes)

    assert cal["calibration_curve_event_floor_met"] is True
    # O/E < 1 and the 95% CI excludes 1 -> the new calibration-in-the-large reason.
    oe = cal["observed_expected_ratio"]
    assert oe < 0.9
    assert cal["observed_expected_ci_high"] < 1.0
    assert any(
        "O/E" in r and "over-prediction" in r for r in cal["miscalibration_reasons"]
    )
    # Slope visibly below 1 (overconfident exaggeration of the latent risk).
    assert cal["calibration_slope"] is not None and cal["calibration_slope"] < 0.85
    # Flexible curve below the diagonal for every well-populated mid-range bin.
    curve = cal["calibration_curve"]
    assert curve is not None
    mid_bins = [pt for pt in curve if 0.4 < pt["mean_predicted"]]
    assert mid_bins and all(pt["observed_rate"] < pt["mean_predicted"] for pt in mid_bins)


def test_small_n_slope_screen_still_fires_below_floor_no_loosening() -> None:
    """The pre-existing n>=8 slope-deviation screen still fires below the floor.

    Event floors SUPPRESS REPORTING, they must not silence the miscalibration
    gate: on a 12-row 6/6 miscalibrated score the slope reason still fires and
    the gate still fails (additive severity, no loosening)."""
    probs = [0.95, 0.92, 0.90, 0.91, 0.88, 0.86, 0.89, 0.87, 0.93, 0.88, 0.86, 0.90]
    outcomes = [1.0] * 6 + [0.0] * 6
    cal = HealthcareHarness._calibration_metrics(probs, outcomes)
    assert cal["calibration_slope_event_floor_met"] is False
    assert cal["calibration_slope"] is not None
    assert any("calibration slope" in r and "ideal 1.0" in r for r in cal["miscalibration_reasons"])

    harness = HealthcareHarness()
    rows = _cohort_rows(probs, outcomes, outcome_col="sepsis_label")
    from libs.harness_core.profiler import profile_tabular_data

    profile = profile_tabular_data("small_n_floor_probe", rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, rows)}
    cal_gate = gates["outcome_calibration_metric_mandate"]
    assert cal_gate.passed is False
    assert "descriptive only" in cal_gate.details  # floor caveat rides along
    assert "sepsis_label" in cal_gate.affected_columns


def test_oe_zero_events_uses_exact_poisson_upper_limit() -> None:
    """O=0 events: the exact two-sided 95% Poisson upper limit 3.689/E."""
    probs = [0.02, 0.03, 0.05, 0.04, 0.06, 0.01]
    cal = HealthcareHarness._calibration_metrics(probs, [0.0] * 6)
    expected = sum(probs)
    assert cal["observed_expected_ratio"] == 0.0
    assert cal["observed_expected_ci_low"] == 0.0
    assert cal["observed_expected_ci_high"] == pytest.approx(3.689 / expected, rel=1e-3)


def test_wilson_pointwise_ci_matches_published_interval() -> None:
    """Known-value check: Wilson 95% CI for 8/10 events is [0.490, 0.943]."""
    import numpy as np

    p = np.full(10, 0.5)
    y = np.array([1.0] * 8 + [0.0] * 2)
    pts = HealthcareHarness._flexible_calibration_curve(p, y, n_bins=1)
    assert len(pts) == 1
    assert pts[0]["n"] == 10
    assert pts[0]["observed_rate"] == pytest.approx(0.8)
    assert pts[0]["ci_low"] == pytest.approx(0.490, abs=0.002)
    assert pts[0]["ci_high"] == pytest.approx(0.943, abs=0.002)


def test_calibration_metrics_are_deterministic() -> None:
    probs, outcomes = _overconfident_500()
    first = HealthcareHarness._calibration_metrics(probs, outcomes)
    second = HealthcareHarness._calibration_metrics(probs, outcomes)
    assert first == second


# ---------------------------------------------------------------------------
# Gate 9 wiring: floor caveats + O/E + the CI-width audit ride in the evidence
# ---------------------------------------------------------------------------

def test_gate9_carries_oe_floor_caveat_and_ci_width_audit() -> None:
    """Full gate path on the 50/50 cohort: O/E in the details, floor caveat in
    the details, and the Wave 2 validation CI-width audit in the evidence."""
    probs = [0.05 + 0.9 * (i / 99.0) for i in range(100)]
    outcomes = [1.0 if i % 2 == 0 else 0.0 for i in range(100)]
    rows = _cohort_rows(probs, outcomes)
    harness = HealthcareHarness()
    from libs.harness_core.profiler import profile_tabular_data

    profile = profile_tabular_data("gate_floor_probe", rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, rows)}
    cal_gate = gates["outcome_calibration_metric_mandate"]
    assert cal_gate.passed is False  # this cohort is miscalibrated by construction
    assert "O/E=" in cal_gate.details
    assert "descriptive only" in cal_gate.details
    assert "100/100" in cal_gate.details

    evidence_pair = cal_gate.evidence["miscalibrated_pairs"][0]
    assert evidence_pair["observed_expected_ratio"] is not None
    assert evidence_pair["calibration_slope_event_floor_met"] is False
    assert evidence_pair["calibration_curve"] is None
    assert evidence_pair["calibration_curve_event_floor_reason"] is not None

    # Item 2 wiring at gate level: the power audit carries the expected-CI-width
    # audit with the two named criteria.
    audit = cal_gate.evidence["power_audit"]
    precision = audit["validation_ci_width_audit"]["readmission_prob"]
    named = {c["criterion"] for c in precision["criteria"]}
    assert named == {"calibration_slope_precision", "c_statistic_precision"}
    assert precision["n_rows"] == 100
    assert precision["effective_n"] == 50
    assert "UNUSABLE precision" in cal_gate.details
    assert "Riley" in cal_gate.details
