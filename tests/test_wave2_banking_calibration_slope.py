"""Wave 2, Item 3 — banking B4a calibration slope/intercept (Cox recalibration).

Banking's B4a block reported Brier + decile reliability + mean-PD-vs-observed
but no Cox calibration slope/intercept anywhere (grep-verified by the panel).
This ports the healthcare harness's pure-NumPy Newton-Raphson logistic
recalibration of the outcome on logit(PD) (Van Calster 2019 / TRIPOD+AI) into
B4a with the same event-floor discipline: >= 100 events AND >= 100
non-events (Report 14 F7/F9: "at least 100 events and 100 non-events to
assess the calibration intercept and slope") - below the floor the numbers
are suppressed WITH the named reason. The slope is reported alongside the
existing PD-vs-observed miscalibration flag (which alone drives severity);
BNK-FIND-04's metric_value stays a float, so the numbers live in the
interpretation note exactly where B4a reports today.
"""

from __future__ import annotations

import re
from typing import Any

from libs.harness_core.profiler import profile_tabular_data
from services.banking_harness.harness import BankingHarness

_SLOPE_PATTERN = re.compile(r"Cox calibration slope=(-?\d+\.\d+), intercept=(-?\d+\.\d+)")


def _bnk04(rows: list[dict[str, Any]]) -> Any:
    profile = profile_tabular_data("scorecard pd monitoring tape", rows,
                                   metadata={"target_column": "is_default"})
    harness = BankingHarness()
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}
    return findings["BNK-FIND-04"]


def _overconfident_rows() -> list[dict[str, Any]]:
    """200 rows at PD 0.60/0.40 with realized event rates 53%/47%.

    Mean PD (50%) equals the observed rate and the Brier stays within its
    tolerance, so the EXISTING PD-vs-observed miscalibration flag stays
    silent - yet the outcome regressed on logit(PD) has slope ~0.30: the
    predictions are far too extreme. Exactly the case the slope exists for.
    100 events / 100 non-events sits right at the assessment floor.
    """
    rows = [{"loan_id": f"L{i:03d}", "pd_model": 0.6, "is_default": 1 if i < 53 else 0}
            for i in range(100)]
    rows += [{"loan_id": f"L{i:03d}", "pd_model": 0.4, "is_default": 1 if (i - 100) < 47 else 0}
             for i in range(100, 200)]
    return rows


def test_b4a_overconfident_pd_flags_slope_below_one_with_intercept() -> None:
    """Overconfident PDs -> slope < 1 flagged with the intercept, reported
    alongside (not instead of) the existing PD-vs-observed machinery."""
    f04 = _bnk04(_overconfident_rows())
    interpretation = f04.interpretation

    match = _SLOPE_PATTERN.search(interpretation)
    assert match is not None, interpretation
    slope, intercept = float(match.group(1)), float(match.group(2))
    assert slope < 0.6          # ~0.30: far below the ideal 1.0
    assert abs(intercept) < 0.1  # the two balanced blocks leave it at ~0

    assert "SLOPE FLAGGED" in interpretation
    assert "overconfident - predictions too extreme (slope < 1)" in interpretation
    assert "100 events / 100 non-events" in interpretation

    # Alongside, not instead: the existing mean-PD-vs-observed check passes
    # (50% vs 50%), so the legacy miscalibration flag stays silent and the
    # slope never hijacks it or the severity inputs.
    assert "mean PD=50.00% vs observed=50.00%" in interpretation
    assert "MISCALIBRATED" not in interpretation
    assert "decile reliability" in interpretation
    # metric_value keeps its documented float shape (EL/event rate).
    assert isinstance(f04.metric_value, float) and f04.metric_value > 0


def test_b4a_small_event_support_suppresses_slope_with_named_floor_reason() -> None:
    """Below 100/100 events/non-events the slope is suppressed WITH the named
    reason - an unstable slope is worse than no slope (Report 14 floor)."""
    rows = [{"loan_id": f"S{i:03d}", "pd_model": round(0.05 + 0.04 * (i % 5), 2),
             "is_default": 1 if i < 3 else 0} for i in range(20)]
    f04 = _bnk04(rows)
    interpretation = f04.interpretation

    assert ("Cox calibration slope/intercept suppressed: 3 events / 17 non-events is below "
            "the >=100/100 assessment floor") in interpretation
    assert ("Report 14: at least 100 events and 100 non-events to assess the calibration "
            "intercept and slope") in interpretation
    assert "SLOPE FLAGGED" not in interpretation
    assert _SLOPE_PATTERN.search(interpretation) is None
    # The legacy B4a fragments remain intact on the same note.
    assert "Brier=" in interpretation
    assert "decile reliability" in interpretation
    assert "mean PD=" in interpretation


def test_b4a_perfectly_separated_pairs_flag_underconfidence() -> None:
    """Perfectly discriminating PDs (0.01 -> no default, 0.99 -> default, 100
    events / 100 non-events) are the textbook underconfidence case: the
    logistic recalibration slope lands well above 1 and is flagged as
    predictions compressed toward the base rate, not silently accepted."""
    rows = [{"loan_id": f"X{i:03d}", "pd_model": 0.01, "is_default": 0} for i in range(100)]
    rows += [{"loan_id": f"X{i:03d}", "pd_model": 0.99, "is_default": 1} for i in range(100, 200)]
    f04 = _bnk04(rows)
    interpretation = f04.interpretation

    match = _SLOPE_PATTERN.search(interpretation)
    assert match is not None, interpretation
    assert float(match.group(1)) > 1.0
    assert "SLOPE FLAGGED" in interpretation
    assert "underconfident - predictions compressed toward the base rate (slope > 1)" in interpretation


def test_b4a_slope_note_absent_below_four_pairs() -> None:
    """Fewer than 4 (PD, outcome) pairs: the whole calibration note (legacy
    behavior) stays silent, so no slope machinery may appear either."""
    rows = [{"loan_id": f"T{i}", "pd_model": 0.3 + 0.1 * i, "is_default": i % 2} for i in range(3)]
    f04 = _bnk04(rows)
    assert "PD calibration check" not in f04.interpretation
    assert "calibration slope" not in f04.interpretation
