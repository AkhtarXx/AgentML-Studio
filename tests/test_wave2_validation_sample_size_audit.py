"""Wave 2 health batch — Item 2: the validation-side sample-size audit.

Evidence anchors (R1 ML-evaluation review, item 5; Report 14 F18/F19,
[VERIFIED]):
- Riley RD, Debray TPA, Collins GS, et al. "Minimum sample size for external
  validation of a clinical prediction model with a binary outcome."
  Stat Med 2021;40(19):4230-4251: to target a 95% CI width of <= 0.2 for the
  calibration slope and <= 0.1 for the c-statistic, their applied example
  required 9,835 participants (177 events), driven by the slope criterion;
  effective n = min(events, non-events) is the binding quantity.
- Collins GS, et al. (external-validation review): ~30% of published
  external-validation c-statistics carried no confidence interval at all -
  hence the audit's standing requirement: a CI next to every point estimate.
- The c-statistic SE here is the Hanley-McNeil large-sample relationship
  (Radiology 1982;143:29-36); the slope SE is the observed Fisher information
  of the logistic recalibration fit on the scored cohort (see
  _expected_validation_precision). Both are closed-form -> deterministic.

The ~9,835-participant fixture reproduces the ORDER OF MAGNITUDE of the
published worked example (it is the same n and ~the same event count, built
as a two-component risk mixture so the LP spread supports the slope target).
The bootstrap AUROC CI (seeded, 200 resamples) is deliberately NOT run at
this scale in unit tests - it already runs in the power audit - because the
audit's expected widths are closed-form and add no resampling variance.
"""

from __future__ import annotations

import math
import random
from typing import Any

import pytest

from libs.harness_core.profiler import profile_tabular_data
from services.healthcare_harness.harness import HealthcareHarness


def _expit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _riley_worked_example_cohort() -> tuple[list[float], list[float]]:
    """9,835-participant / ~177-event validation cohort (two-component risk mix).

    93% low-risk patients (logit ~ N(-5.6, 0.3), risk ~ 0.4%) and 7% enriched
    patients (logit ~ N(-1.45, 0.5), risk ~ 19%) -> prevalence ~1.8%, matching
    the Riley et al. applied example's outcome fraction; the between-component
    logit spread is what lets 177 events carry the slope precision target.
    """
    rng = random.Random("riley_d")
    probs: list[float] = []
    ys: list[float] = []
    for _ in range(9835):
        if rng.random() < 0.93:
            lp = rng.gauss(-5.6, 0.3)
        else:
            lp = rng.gauss(-1.45, 0.5)
        p = _expit(lp)
        probs.append(p)
        ys.append(1.0 if rng.random() < p else 0.0)
    return probs, ys


def _underpowered_200_8_30_rows() -> list[dict[str, Any]]:
    """200 rows, EXACTLY 8 events, 30 candidate predictors + a scored column."""
    rng = random.Random("up200b")
    rows: list[dict[str, Any]] = []
    for i in range(200):
        row: dict[str, Any] = {
            "patient_id": f"PT-UP-{i:04d}",
            "readmission_prob": round(0.05 + 0.10 * rng.random(), 6),
            "readmission_30d": 1 if i < 8 else 0,
        }
        for j in range(30):
            row[f"predictor_{j:02d}"] = round(rng.uniform(0.0, 1.0), 4)
        rows.append(row)
    return rows


def _well_powered_4000_cohort() -> tuple[list[float], list[float]]:
    rng = random.Random("u4000")
    probs: list[float] = []
    ys: list[float] = []
    for _ in range(4000):
        lp = rng.gauss(0.0, 1.6)
        p = _expit(lp)
        probs.append(p)
        ys.append(1.0 if rng.random() < p else 0.0)
    return probs, ys


def _criteria(audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["criterion"]: c for c in audit["criteria"]}


# ---------------------------------------------------------------------------
# The published worked example's order of magnitude PASSES both criteria
# ---------------------------------------------------------------------------

def test_riley_worked_example_scale_cohort_passes_both_criteria() -> None:
    """>=9,835 participants / 177 events: both expected CI widths within the
    published targets (slope <= 0.2, c-statistic <= 0.1) - the audit says the
    cohort CAN support precise slope/c-statistic estimates, exactly the
    conclusion Riley et al. sized it for."""
    probs, ys = _riley_worked_example_cohort()
    audit = HealthcareHarness._expected_validation_precision(probs, ys)

    assert audit is not None
    assert audit["n_rows"] == 9835
    assert 100 <= audit["n_events"] <= 250  # ~177 events: the order of magnitude
    assert audit["n_events"] == 177  # pinned for the seeded construction
    assert audit["effective_n"] == audit["n_events"]

    crit = _criteria(audit)
    assert set(crit) == {"calibration_slope_precision", "c_statistic_precision"}
    assert crit["calibration_slope_precision"]["expected_ci_width"] <= 0.20
    assert crit["calibration_slope_precision"]["precision_usable"] is True
    assert crit["c_statistic_precision"]["expected_ci_width"] <= 0.10
    assert crit["c_statistic_precision"]["precision_usable"] is True
    assert audit["any_criterion_unusable"] is False
    assert "Riley" in audit["precision_targets_provenance"]
    assert "9,835" in audit["precision_targets_provenance"]


# ---------------------------------------------------------------------------
# The 200-row / 8-event / 30-predictor cohort FAILS per named criterion
# ---------------------------------------------------------------------------

def test_underpowered_200_rows_8_events_fails_per_named_criterion() -> None:
    probs = [float(r["readmission_prob"]) for r in _underpowered_200_8_30_rows()]
    ys = [float(r["readmission_30d"]) for r in _underpowered_200_8_30_rows()]
    audit = HealthcareHarness._expected_validation_precision(probs, ys)

    assert audit["n_rows"] == 200 and audit["n_events"] == 8
    assert audit["effective_n"] == 8
    crit = _criteria(audit)
    assert crit["calibration_slope_precision"]["expected_ci_width"] > 0.20
    assert crit["calibration_slope_precision"]["precision_usable"] is False
    assert crit["c_statistic_precision"]["expected_ci_width"] > 0.10
    assert crit["c_statistic_precision"]["precision_usable"] is False
    assert audit["any_criterion_unusable"] is True


def test_underpowered_cohort_gate_and_finding_carry_named_criteria() -> None:
    """Full harness path on the 200/8/30 cohort: gate 9's power audit and the
    hc_finding_validation_sample_size_audit finding both flag the two named
    criteria, alongside the pre-existing EPV screen (additive, no loosening)."""
    rows = _underpowered_200_8_30_rows()
    harness = HealthcareHarness()
    profile = profile_tabular_data("underpowered_probe", rows)

    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, rows)}
    cal_gate = gates["outcome_calibration_metric_mandate"]
    assert cal_gate.passed is False  # EPV 8/30 < 10 breaches (pre-existing)
    audit = cal_gate.evidence["power_audit"]
    assert audit["epv_lt_10"] is True
    assert audit["events_per_variable"] == pytest.approx(8 / 30, abs=0.01)
    precision = audit["validation_ci_width_audit"]["readmission_prob"]
    named = {c["criterion"]: c["precision_usable"] for c in precision["criteria"]}
    assert named == {"calibration_slope_precision": False, "c_statistic_precision": False}
    assert "UNUSABLE precision" in cal_gate.details
    assert "effective n = 8" in cal_gate.details
    assert "Riley" in cal_gate.details  # provenance cited in the gate text

    findings = {
        f.finding_id: f
        for f in harness.compute_real_data_findings(profile, sample_rows=rows)
    }
    finding = findings["hc_finding_validation_sample_size_audit"]
    assert finding.severity == "warning"
    assert finding.affected_columns == ["readmission_prob", "readmission_30d"]
    assert finding.metric_value["n_events"] == 8
    assert finding.metric_value["effective_n"] == 8
    criteria = {c["criterion"] for c in finding.metric_value["criteria"]}
    assert criteria == {"calibration_slope_precision", "c_statistic_precision"}
    assert all(not c["precision_usable"] for c in finding.metric_value["criteria"])
    # The Collins finding (30% of c-statistics reported no CI) and the Riley
    # worked example are cited in the interpretation.
    assert "9,835" in finding.interpretation
    assert "30%" in finding.interpretation
    assert "95% CI next to every point estimate" in finding.recommended_action
    assert "preliminary" in finding.recommended_action


def test_well_powered_cohort_emits_insight_finding_with_usable_criteria() -> None:
    """4,000-row balanced cohort: both criteria usable -> insight-severity
    finding that still demands CI reporting next to point estimates."""
    probs, ys = _well_powered_4000_cohort()
    audit = HealthcareHarness._expected_validation_precision(probs, ys)
    crit = _criteria(audit)
    assert crit["calibration_slope_precision"]["precision_usable"] is True
    assert crit["c_statistic_precision"]["precision_usable"] is True
    assert audit["any_criterion_unusable"] is False

    rows = [
        {"patient_id": f"PT-WP-{i:05d}", "readmission_prob": round(p, 6), "readmission_30d": int(y)}
        for i, (p, y) in enumerate(zip(probs, ys))
    ]
    harness = HealthcareHarness()
    profile = profile_tabular_data("well_powered_probe", rows)
    findings = {
        f.finding_id: f
        for f in harness.compute_real_data_findings(profile, sample_rows=rows)
    }
    finding = findings["hc_finding_validation_sample_size_audit"]
    assert finding.severity == "insight"
    assert all(c["precision_usable"] for c in finding.metric_value["criteria"])
    assert "95% CI next to every point estimate" in finding.recommended_action


# ---------------------------------------------------------------------------
# Determinism and degenerate guards
# ---------------------------------------------------------------------------

def test_audit_is_deterministic() -> None:
    probs, ys = _riley_worked_example_cohort()
    first = HealthcareHarness._expected_validation_precision(probs, ys)
    second = HealthcareHarness._expected_validation_precision(probs, ys)
    assert first == second


def test_audit_requires_both_classes() -> None:
    assert HealthcareHarness._expected_validation_precision([0.3, 0.4], [1.0, 1.0]) is None
    assert HealthcareHarness._expected_validation_precision([0.3, 0.4], [0.0, 0.0]) is None
    assert HealthcareHarness._expected_validation_precision([], []) is None


def test_hanley_mcneil_width_shrinks_with_events() -> None:
    """More events -> tighter expected c-statistic width (the monotonicity that
    makes the audit a sample-size statement, not a coin flip)."""
    rng = random.Random("hm_mono")
    small_probs: list[float] = []
    small_ys: list[float] = []
    for _ in range(200):
        lp = rng.gauss(0, 1.5)
        p = _expit(lp)
        small_probs.append(p)
        small_ys.append(1.0 if rng.random() < p else 0.0)
    big_probs, big_ys = [], []
    for _ in range(2000):
        lp = rng.gauss(0, 1.5)
        p = _expit(lp)
        big_probs.append(p)
        big_ys.append(1.0 if rng.random() < p else 0.0)
    small_audit = HealthcareHarness._expected_validation_precision(small_probs, small_ys)
    big_audit = HealthcareHarness._expected_validation_precision(big_probs, big_ys)
    small_c = _criteria(small_audit)["c_statistic_precision"]["expected_ci_width"]
    big_c = _criteria(big_audit)["c_statistic_precision"]["expected_ci_width"]
    assert big_c < small_c
