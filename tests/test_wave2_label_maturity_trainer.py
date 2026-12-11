"""Wave 2, Item 1 — label maturity in the trainer (R1 item 8 / R2 item 11).

Evidence anchor (Report 11 F8, the strongest measured leakage story in the
corpus): fraud labels mature at median 7-day chargeback delay and 15% never
mature; training on all rows with labels-known-today measured AUC-PR 0.158
vs 0.930 with 14-day-matured labels (synthetic fixed-seed), costing 11.8
points of fraud-cost savings. The trainer therefore needs label-maturity
metadata (``maturation_window_days`` / ``label_available_time``) and a
fit-time check that names - and, when declared, excludes - rows whose labels
cannot have matured by the snapshot as-of time, degrading gracefully (silent)
on datasets without arrival-timestamp data.

The chargeback fixture reproduces the F8 censoring MECHANISM (labels arrive
T+7, 15% never, recent vintages censored to 0) and the metric lie it causes:
the naive run's reported test prevalence understates the true matured
prevalence because censored labels read as negatives ("recent months look
artificially clean"). It does NOT reproduce the F8 model-degradation
magnitude (0.158 -> 0.930): on this single-feature linear fixture the
mislabeled rows do not measurably move the fitted model, and the earlier
probe gap (0.417 vs 0.664) turned out to be a budget-timeout artifact, not
the censoring mechanism. The direction of the metric lie is asserted only
where it is mechanically guaranteed (prevalence understatement), never
invented.
"""

from __future__ import annotations

import math
import random
from datetime import date, timedelta
from typing import Any

import pytest

from libs.harness_core.training_split import build_split_manifest
from studio.trainer import (
    TrainingConfig,
    _LABEL_MATURATION_WINDOWS,
    train_baseline,
    verify_training_run,
)

DATASET = "card chargeback disbursement tape"
TARGET = "is_chargeback_fraud"
BASE = date(2026, 1, 1)
SNAPSHOT_LAST_DAY = 119  # 2026-04-30: the latest event in the snapshot
CUTOFF_DAY = 84  # 2026-03-26: 70% train / 30% test temporal split


def _chargeback_snapshot(days: int = 120, seed: int = 20260211) -> tuple[list[dict[str, Any]], list[bool]]:
    """Deterministic chargeback-style snapshot plus the ground-truth labels.

    ``card_charge_amount`` is the only fraud signal; ``merchant`` is noise. A
    fraud row's label is only visible in the snapshot once its chargeback has
    arrived by the snapshot edge (event + 7 days, and never for a drawn 15%
    of fraud rows); pending and never-maturing rows therefore carry a NULL
    ``label_available_at`` and show label 0 - exactly the F8 censoring. The
    returned ground truth (parallel list of true fraud flags) lets tests
    measure the metric lie the censored labels cause.
    """
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    truth: list[bool] = []
    for index in range(days):
        stress = rng.random()
        amount = round(20.0 + 155.0 * stress, 2)
        p = 1.0 / (1.0 + math.exp(-(2.6 * stress - 1.9)))
        fraud = rng.random() < p
        never = fraud and rng.random() < 0.15
        pending = fraud and index + 7 > days - 1
        arrival = None if (never or pending) else (index + 7 if fraud else index)
        rows.append({
            "disbursement_date": (BASE + timedelta(days=index)).isoformat(),
            "observation_window_months": 1,
            "card_charge_amount": amount,
            "merchant": f"M{rng.randrange(12):02d}",
            "label_available_at": (BASE + timedelta(days=arrival)).isoformat() if arrival is not None else None,
            TARGET: 1 if (fraud and not never and not pending) else 0,
        })
        truth.append(fraud)
    return rows, truth


def _chargeback_rows(days: int = 120, seed: int = 20260211) -> list[dict[str, Any]]:
    return _chargeback_snapshot(days, seed)[0]


def _temporal_manifest(rows: list[dict[str, Any]], *, version: int = 1) -> Any:
    return build_split_manifest(
        DATASET, version, rows, target=TARGET, time_column="disbursement_date",
        cutoff=(BASE + timedelta(days=CUTOFF_DAY)).isoformat(), seed=7,
    )


def _plain_config() -> TrainingConfig:
    # budget_seconds is raised for fixture determinism only: the pre-existing
    # adversarial-validation screen (studio.shift.compare, notebook stack) costs
    # ~9s on this 7-column fixture, so the 10s default budget would make the
    # selected candidate load-dependent (a timed-out candidate falls back to the
    # constant model and breaks score-equality assertions nondeterministically).
    return TrainingConfig(task="classification", features=["card_charge_amount", "merchant"],
                          budget_seconds=60)


def _maturity_warnings(report: dict) -> list[str]:
    return [w for w in report["warnings"] if "immature-label rows" in w]


# ---------------------------------------------------------------------------
# (c) the per-domain default-windows registry stays provisional
# ---------------------------------------------------------------------------

def test_label_maturation_window_registry_is_provisional() -> None:
    """Fraud 14-day chargeback / credit 90+ DPD / readmission 30-day defaults,
    each explicitly labeled provisional - confirm profile (the OTIF pattern:
    a named profile is a benchmark, a default is a placeholder)."""
    assert {key: value["days"] for key, value in _LABEL_MATURATION_WINDOWS.items()} == {
        "fraud": 14, "credit": 90, "readmission": 30,
    }
    for style, entry in _LABEL_MATURATION_WINDOWS.items():
        assert entry["profile"] == "provisional_default"
        assert "provisional, confirm profile" in str(entry["source"])
    fraud = _LABEL_MATURATION_WINDOWS["fraud"]
    assert "7-day" in str(fraud["source"]) and "0.158" in str(fraud["source"])


# ---------------------------------------------------------------------------
# (b)+(d) naive training flags immature rows without changing behavior
# ---------------------------------------------------------------------------

def test_chargeback_snapshot_naive_training_flags_immature_rows() -> None:
    """Trained naively (no declared window) the maturity finding names the
    immature rows via the banking harness's BNK-FIND-15 heuristic - flag-only,
    never a block: scores must be byte-identical to a control whose
    token-matching columns are renamed (today's behavior, no false positives)."""
    rows = _chargeback_rows()
    manifest = _temporal_manifest(rows)
    naive = train_baseline(rows, manifest, _plain_config())

    assert naive["industry"] == "banking"
    maturity = naive["label_maturity"]
    assert maturity is not None
    assert maturity["status"] == "flagged"
    assert maturity["mode"] == "harness_heuristic"
    assert maturity["window_days"] == 14
    assert maturity["domain"] == "fraud"
    assert maturity["provisional"] is True
    # The last 14 days of the 120-day snapshot cannot have matured labels; the
    # cutoff at day 84 keeps every one of them in the test partition.
    assert maturity["train_rows_flagged"] == 0
    assert maturity["test_rows_flagged"] == 14
    assert maturity["reference_time"] == "2026-04-30T00:00:00+00:00"
    assert "0.158" in maturity["evidence"] and "0.930" in maturity["evidence"]

    warnings = _maturity_warnings(naive)
    assert len(warnings) == 1
    assert "immature-label rows flagged: 14 (0 train, 14 test)" in warnings[0]
    assert "provisional" in warnings[0] and "confirm profile" in warnings[0]

    # Flag-only: no behavior change vs the renamed-column control.
    control_rows = [
        {**{"settle_day": row["disbursement_date"], "win_hint": row["observation_window_months"]},
         **{key: value for key, value in row.items()
            if key not in ("disbursement_date", "observation_window_months")}}
        for row in rows
    ]
    control_manifest = build_split_manifest(
        DATASET, 1, control_rows, target=TARGET, time_column="settle_day",
        cutoff=(BASE + timedelta(days=CUTOFF_DAY)).isoformat(), seed=7,
    )
    control = train_baseline(control_rows, control_manifest, _plain_config())
    assert control["label_maturity"] is None
    assert _maturity_warnings(control) == []
    assert control["test"]["support"] == naive["test"]["support"] == 36
    assert control["test"]["scores"] == naive["test"]["scores"]
    assert control["selected"] == naive["selected"]


# ---------------------------------------------------------------------------
# (b) declared window: exclusion == the matured-vintages-only baseline
# ---------------------------------------------------------------------------

def test_chargeback_maturation_window_exclusion_matches_matured_baseline() -> None:
    """With the maturation window set, the trainer's scores match a
    matured-vintages-only baseline trained both ways in this test: the
    auto-excluded run and the manually pre-filtered run agree exactly."""
    rows = _chargeback_rows()
    manifest = _temporal_manifest(rows)
    windowed = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["card_charge_amount", "merchant"],
        maturation_window_days=14, budget_seconds=60,
    ))

    maturity = windowed["label_maturity"]
    assert maturity["status"] == "excluded"
    assert maturity["mode"] == "declared_window"
    assert maturity["window_days"] == 14
    assert maturity["window_source"] == "config.maturation_window_days"
    assert maturity["provisional"] is False
    assert maturity["train_rows_flagged"] == 0
    assert maturity["test_rows_flagged"] == 14
    warnings = _maturity_warnings(windowed)
    assert len(warnings) == 1
    assert "immature-label rows excluded: 14 (0 train, 14 test)" in warnings[0]
    assert "Report 11 F8" in warnings[0]

    # Matured-vintages-only baseline: event + 14 days must clear the snapshot
    # as-of time (2026-04-30), i.e. disbursement on or before 2026-04-16.
    matured = [row for row in rows if row["disbursement_date"] <= "2026-04-16"]
    matured_manifest = _temporal_manifest(matured)
    baseline = train_baseline(matured, matured_manifest, _plain_config())

    assert windowed["test"]["support"] == baseline["test"]["support"] == 22
    assert windowed["selected"] == baseline["selected"]
    assert windowed["test"]["scores"] == baseline["test"]["scores"]

    # The replay applies the same declared filter and reproduces the run.
    verify_training_run(rows, manifest, windowed)


def test_chargeback_arrival_column_excludes_never_maturing_rows() -> None:
    """Declared per-row label arrivals: the 15%-never rows (NULL arrival) are
    excluded from TRAINING as well as test - the F8 never-maturing case -
    and the scores match a recorded-arrivals-only baseline exactly."""
    rows = _chargeback_rows()
    manifest = _temporal_manifest(rows)
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["card_charge_amount", "merchant"],
        label_available_time="label_available_at", budget_seconds=60,
    ))

    maturity = report["label_maturity"]
    assert maturity["status"] == "excluded"
    assert maturity["mode"] == "declared_arrivals"
    assert maturity["label_available_time"] == "label_available_at"
    expected_train = sum(1 for index in manifest.train_indices if rows[index]["label_available_at"] is None)
    expected_test = sum(1 for index in manifest.test_indices if rows[index]["label_available_at"] is None)
    # The never-maturing rows scatter across old vintages, so the exclusion
    # genuinely bites the training partition.
    assert expected_train > 0
    assert maturity["train_rows_flagged"] == expected_train
    assert maturity["test_rows_flagged"] == expected_test
    warning = _maturity_warnings(report)[0]
    assert "immature-label rows excluded:" in warning
    assert "never-maturing" in warning

    arrived = [row for row in rows if row["label_available_at"] is not None]
    arrived_manifest = _temporal_manifest(arrived)
    baseline = train_baseline(arrived, arrived_manifest, _plain_config())
    assert report["test"]["scores"] == baseline["test"]["scores"]
    verify_training_run(rows, manifest, report)


# ---------------------------------------------------------------------------
# the F8 mechanism: censored labels make naive metrics lie
# ---------------------------------------------------------------------------

def test_naive_reported_prevalence_understates_true_matured_prevalence() -> None:
    """The mechanically guaranteed direction of the F8 case: recent-vintage
    labels are censored to 0, so a naive run's reported test prevalence
    understates the true matured prevalence - "recent months look artificially
    clean" (BNK-FIND-15), the mechanism behind the measured 0.158-vs-0.930
    AUC-PR regression.

    Honest limitation, asserted nowhere as a model claim: on this single-feature
    linear fixture the mislabeled training rows do not measurably degrade the
    fitted model (an earlier probe's naive-vs-matured PR-AUC gap turned out to
    be a training-budget timeout artifact, not censoring), so the F8
    model-degradation MAGNITUDE is reported as unreproduced rather than faked
    by tuning the fixture."""
    rows, truth = _chargeback_snapshot()
    manifest = _temporal_manifest(rows)
    naive = train_baseline(rows, manifest, _plain_config())

    test_positions = list(manifest.test_indices)
    shown = sum(rows[index][TARGET] for index in test_positions) / len(test_positions)
    actual_true = sum(truth[index] for index in test_positions) / len(test_positions)
    assert naive["label_maturity"]["status"] == "flagged"
    assert abs(naive["test"]["scores"]["prevalence"] - shown) < 1e-9
    # Every censored fraud in the test partition reads as a negative: the
    # naive report understates the true event rate it was measured against.
    assert actual_true > shown
    censored = [index for index in test_positions if rows[index]["label_available_at"] is None]
    assert censored and all(rows[index][TARGET] == 0 for index in censored)
    assert any(truth[index] for index in censored)
    # With the window declared, scoring is restricted to the matured vintages:
    # the reported prevalence is then the matured-region shown rate, which no
    # longer includes the censored block at all.
    windowed = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["card_charge_amount", "merchant"],
        maturation_window_days=14, budget_seconds=60,
    ))
    kept = [index for index in test_positions if rows[index]["disbursement_date"] <= "2026-04-16"]
    matured_shown = sum(rows[index][TARGET] for index in kept) / len(kept)
    assert windowed["test"]["support"] == len(kept)
    assert abs(windowed["test"]["scores"]["prevalence"] - matured_shown) < 1e-9


# ---------------------------------------------------------------------------
# (d) graceful degradation + honest config errors
# ---------------------------------------------------------------------------

def test_label_maturity_silent_without_arrival_timestamp_data() -> None:
    """Datasets without arrival-timestamp data keep today's behavior: no
    label_maturity block, no warning - both on an untimestamped random split
    and on a timestamped dataset the harness heuristic does not flag."""
    rows = _chargeback_rows()

    # (a) no time column at all: the audit never runs.
    random_manifest = build_split_manifest(DATASET, 3, rows, target=TARGET, seed=5)
    report = train_baseline(rows, random_manifest, _plain_config())
    assert report["label_maturity"] is None
    assert _maturity_warnings(report) == []

    # (b) timestamped but not maturity-shaped (renamed token columns): the
    # harness heuristic does not fire, so the trainer stays silent.
    plain_rows = [
        {**{"event_day": row["disbursement_date"]},
         **{key: value for key, value in row.items() if key != "disbursement_date"}}
        for row in rows
    ]
    plain_rows = [
        {key: value for key, value in row.items() if key != "observation_window_months"}
        for row in plain_rows
    ]
    temporal_manifest = build_split_manifest(
        DATASET, 4, plain_rows, target=TARGET, time_column="event_day",
        cutoff=(BASE + timedelta(days=CUTOFF_DAY)).isoformat(), seed=7,
    )
    plain_report = train_baseline(plain_rows, temporal_manifest, _plain_config())
    assert plain_report["label_maturity"] is None
    assert _maturity_warnings(plain_report) == []


def test_declared_arrivals_on_fully_recorded_labels_report_clean() -> None:
    """Declared metadata that finds no immature rows reports the clean verdict
    (counts zero, no warning) instead of staying invisible. Recorded-arrival
    mode is the reachable case: every label in the subset has a recorded
    arrival at or before the snapshot as-of time.

    Note: a window-mode clean verdict is unreachable by construction - the
    snapshot's own edge can never clear a window anchored to itself
    (yesterday's transactions never have matured chargebacks), which is the
    honest semantics of the F8 gate: the immature tail exists relative to
    the data's today."""
    rows = _chargeback_rows()
    arrived = [row for row in rows if row["label_available_at"] is not None]
    manifest = _temporal_manifest(arrived)
    declared = train_baseline(arrived, manifest, TrainingConfig(
        task="classification", features=["card_charge_amount", "merchant"],
        label_available_time="label_available_at", budget_seconds=60,
    ))
    plain = train_baseline(arrived, manifest, _plain_config())

    assert declared["label_maturity"]["status"] == "clean"
    assert declared["label_maturity"]["mode"] == "declared_arrivals"
    assert declared["label_maturity"]["train_rows_flagged"] == 0
    assert declared["label_maturity"]["test_rows_flagged"] == 0
    assert _maturity_warnings(declared) == []
    assert declared["test"]["scores"] == plain["test"]["scores"]


def test_declared_window_without_any_time_data_is_a_config_error() -> None:
    """Declaring a maturation window on a dataset with no time axis is an
    explicit misconfiguration: a named error, not silent naivete."""
    rows = [
        {"amount": 100.0 + index, "merchant": f"M{index % 7}", TARGET: index % 3}
        for index in range(40)
    ]
    manifest = build_split_manifest(DATASET, 5, rows, target=TARGET, seed=3)
    with pytest.raises(ValueError, match="maturation_window_days requires"):
        train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["amount", "merchant"],
            maturation_window_days=14,
        ))
