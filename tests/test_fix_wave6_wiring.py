"""Fix wave 6 — THE WIRING: the wave-3/5 identity-family findings flow into
the trainer's leakage exclusions (R12 §4, the single prescribed fix).

R12's measured failure (fixes/R12_WAVE5_REVIEW.md §4): the three wave-5
CRITICAL findings (core_stat_target_identity_sum_leak,
core_stat_target_leakage_multiclass_label_map, core_stat_train_only_columns)
and the wave-3 datetime-identity finding
(core_stat_target_identity_datetime_leak) were findings-only — they never
reached ``leakage_exclusions``. Measured consequences: the Bike sum-identity
leak rode the matrix (sealed RMSE 0.000044 vs honest 40.23), the Descript
oracle gave inner logloss 0.02505 vs honest 2.20349, ``check``'s ``blocked``
stayed empty while the WIRED wave-1 AUROC finding (Higgs Weight) correctly
put Weight in blocked -> ok=False. ``leakage_exclusions`` knew exactly the
3 wave-1 ids.

The wiring (R12 §4's prescription, the KC1-wave-1 precedent):
1. four exclude-unless-confirmed branches in ``leakage_exclusions`` —
   auto-blocking in ``check`` AND refusing at ``_validate_features``;
2. the ``confirmed_features`` escape hatch covers all four (the KC5 §3.5
   domain-rule escape from wave 3 stays the contract);
3. the ``test_partition_columns`` metadata channel is fed by the one studio
   caller that knows the declared test partition's schema — ``train_baseline``
   (R12 W2f: the channel was fed by no studio caller, so the train-only
   screen was silent in every real flow).
"""

from __future__ import annotations

import json
import random
from datetime import datetime as _dt
from pathlib import Path
from typing import Any

import pytest

from libs.harness_core.training_split import build_split_manifest
from studio.trainer import (
    TrainingConfig,
    _partition_present_columns,
    harness_payload,
    leakage_exclusions,
    train_baseline,
    verify_training_run,
)


def _ledger(tmp_path: Path) -> Path:
    return tmp_path / "ledger.sqlite"


# ---------------------------------------------------------------------------
# Fixtures: the R12 probe shapes, scaled so every screen's row guard clears
# on the trainer's FIT partition (train 80% -> inner fit 75%).
# ---------------------------------------------------------------------------


def _bike_rows(n: int = 120, seed: int = 11) -> list[dict[str, Any]]:
    """The KC9 shape (the wave-5 screens suite's fixture, n raised to 120):
    casual + registered == count EXACTLY on every row."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n):
        casual = rng.randint(1, 60)
        registered = rng.randint(10, 200)
        rows.append({
            "datetime": f"2011-03-{(i % 28) + 1:02d} {i % 24:02d}:00:00",
            "season": (i % 4) + 1,
            "holiday": i % 11 == 0,
            "weather": (i % 3) + 1,
            "temp": round(0.1 * (i % 30) + 5.0, 1),
            "humidity": (i * 7) % 90,
            "windspeed": (i * 3) % 40,
            "casual": casual,
            "registered": registered,
            "count": casual + registered,  # the exact sum identity
        })
    return rows


def _sf_crime_rows(n: int = 100, seed: int = 21) -> list[dict[str, Any]]:
    """The KC11 shape (the wave-5 screens suite's fixture minus the key-guard
    columns, n parameterized): a 5-class string target, a deterministic label
    oracle (Descript) and a post-outcome column (Resolution) over independent
    categoricals."""
    rng = random.Random(seed)
    categories = ["WARRANTS", "ASSAULT", "DRUG/NARCOTIC", "LARCENY/THEFT", "TRESPASS"]
    districts = ["SOUTHERN", "MISSION", "NORTHERN", "BAYVIEW", "TENDERLOIN"]
    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        category = categories[i % len(categories)]
        rows.append({
            "Dates": f"2014-0{(i % 3) + 1}-15 12:00:00",
            "Category": category,
            "Descript": f"{category} - VARIANT {i % 3}",  # deterministic function of Category
            "DayOfWeek": weekdays[i % 7],
            "PdDistrict": districts[rng.randrange(5)],
            "Resolution": "NONE" if i % 4 else "ARREST, BOOKED",  # post-outcome
        })
    return rows


def _taxi_rows(n: int = 80) -> list[dict[str, Any]]:
    """The KC7 shape (the wave-5 screens suite's datetime fixture, n raised to
    80): trip_duration == dropoff_datetime - pickup_datetime exactly."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        pickup_epoch = 1456790400 + i * 7400
        duration = 300 + (i * 53 % 2700)
        rows.append({
            "pickup_datetime": _dt.fromtimestamp(pickup_epoch).strftime("%Y-%m-%d %H:%M:%S"),
            "dropoff_datetime": _dt.fromtimestamp(pickup_epoch + duration).strftime("%Y-%m-%d %H:%M:%S"),
            "passenger_count": (i % 5) + 1,
            "trip_duration": duration,
        })
    return rows


_BIKE_HONEST_FEATURES = ["season", "holiday", "temp", "windspeed"]
# (weather/humidity stay OUT of the honest set: the fixture's datetime column
# routes the payload to the TIMESERIES harness, whose PRE-EXISTING unlagged-
# exogenous domain rule blocks exactly those two — orthogonal to wave 6.)


# ---------------------------------------------------------------------------
# (a) KC9 Bike-shaped: refusal + the honest sealed score restored
# ---------------------------------------------------------------------------


def test_bike_sum_identity_members_refused_at_intake(tmp_path) -> None:
    """R12's W1 probe, post-wiring: declaring the identity members as
    features REFUSES, naming both — the sealed-0.000044 ride is over. The
    check side flips with it: casual/registered leave safe_features for
    blocked (the AUROC-family precedent's behavior)."""
    from studio.notebook import check

    rows = _bike_rows()
    manifest = build_split_manifest("bike_wave6", 1, rows, target="count")
    with pytest.raises(ValueError) as excinfo:
        train_baseline(rows, manifest, TrainingConfig(
            task="regression", features=[*_BIKE_HONEST_FEATURES, "casual", "registered"]),
            holdout_ledger=_ledger(tmp_path))
    message = str(excinfo.value)
    assert "excluded by policy" in message
    assert "casual" in message and "registered" in message  # both members listed
    assert "confirmed_features" in message  # the escape hatch is explained
    # check-block: the CRITICAL now joins blocked like the wired AUROC family.
    report = check(rows, target="count", name="bike_wave6_check")
    assert {"casual", "registered"} <= set(report.blocked)
    assert "KC9" in report.blocked["casual"] and "KC9" in report.blocked["registered"]
    assert not {"casual", "registered"} & set(report.safe_features)


def test_bike_honest_sealed_rmse_restored_and_override_trains(tmp_path) -> None:
    """The honest run (no identity members) seals an HONEST double-digit RMSE;
    the confirmed_features override keeps the operator's explicit choice
    trainable — and measurably rides the identity down to ~0, the exact leak
    R12 measured at sealed 0.000044 when nothing refused it. Replay pinned."""
    rows = _bike_rows()
    manifest = build_split_manifest("bike_wave6_honest", 1, rows, target="count")
    honest = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=_BIKE_HONEST_FEATURES), holdout_ledger=_ledger(tmp_path))
    assert honest["test"]["scores"]["rmse"] > 20.0  # the honest band, not the 0.000044 seal
    verify_training_run(rows, manifest, honest)
    override = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=[*_BIKE_HONEST_FEATURES, "casual", "registered"],
        confirmed_features=["casual", "registered"]), holdout_ledger=_ledger(tmp_path))
    assert override["test"]["scores"]["rmse"] < 1.0  # the oracle, by explicit operator choice
    assert honest["test"]["scores"]["rmse"] > 20 * override["test"]["scores"]["rmse"]
    verify_training_run(rows, manifest, override)


# ---------------------------------------------------------------------------
# (b) KC11 Descript-shaped multiclass: refusal + the honest inner logloss
# ---------------------------------------------------------------------------


def test_descript_label_map_refused_at_intake(tmp_path) -> None:
    """R12's W2 probe, post-wiring: the label-oracle feature REFUSES by name,
    and `check` blocks it (blocked was {} pre-wave-6 while the critical led
    the issues list)."""
    from studio.notebook import check

    rows = _sf_crime_rows()
    manifest = build_split_manifest("sf_wave6", 1, rows, target="Category")
    with pytest.raises(ValueError) as excinfo:
        train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["DayOfWeek", "PdDistrict", "Descript"]),
            holdout_ledger=_ledger(tmp_path))
    assert "excluded by policy" in str(excinfo.value)
    assert "Descript" in str(excinfo.value)
    report = check(rows, target="Category", name="sf_wave6_check")
    assert "Descript" in report.blocked
    assert "KC11" in report.blocked["Descript"]
    assert "Descript" not in report.safe_features


def test_descript_oracle_inner_logloss_contrast_and_escape_hatch(tmp_path) -> None:
    """R12 measured inner logloss 0.02505 (oracle riding) vs 2.20349 (honest)
    on the union; post-wiring the oracle is reachable ONLY through the
    confirmed_features hatch — the honest feature set is the default path.
    n=600: R12 measured that at 60 rows LightGBM's min_data_in_leaf makes no
    splits and the oracle cannot ride — the leak shows at the 600-row scale."""
    pytest.importorskip("lightgbm")
    rows = _sf_crime_rows(600)
    manifest = build_split_manifest("sf_wave6_contrast", 1, rows, target="Category")
    honest = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["DayOfWeek", "PdDistrict"], boosting=True,
        budget_seconds=300), holdout_ledger=_ledger(tmp_path))
    honest_inner = {e["candidate"]: e for e in honest["validation"]}["lightgbm"]["scores"]["logloss"]
    assert honest_inner > 1.2  # ~ the ln(5) prior: independent features carry nothing
    verify_training_run(rows, manifest, honest)
    override = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["DayOfWeek", "PdDistrict", "Descript"], boosting=True,
        budget_seconds=300, confirmed_features=["Descript"]), holdout_ledger=_ledger(tmp_path))
    oracle_inner = {e["candidate"]: e for e in override["validation"]}["lightgbm"]["scores"]["logloss"]
    assert oracle_inner < 0.5  # the label map IS the answer in disguise
    assert honest_inner > 2 * oracle_inner  # the R12-contrast shape at fixture scale
    verify_training_run(rows, manifest, override)


# ---------------------------------------------------------------------------
# (c) the WIRED wave-1 AUROC family: Higgs Weight behavior unchanged
# ---------------------------------------------------------------------------


def _higgs_weight_oracle_rows(n: int = 80) -> list[dict[str, Any]]:
    """The KC6 §2 shape (test_fix_wave3_screens' fixture, n raised to 80):
    Weight alone separates the label deterministically — AUROC 0.0000. The
    scale matters for the TRAINER side: the harness payload sees the inner
    FIT partition (75% of 80% = 48 rows here), which must clear the AUROC
    screen's >=30-row floor (at the screens suite's n=40 the fit side is 24
    rows and the screen's row guard correctly stays silent)."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        is_signal = i % 2 == 0
        weight = 0.001 + 0.0001 * (i % 20) if is_signal else 0.02 + 0.0005 * (i % 20)
        rows.append({
            "EventId": i + 1,
            "DER_mass_MMC": 90.0 + (i * 7 % 60),
            "Weight": round(weight, 6),
            "Label": "s" if is_signal else "b",
        })
    return rows


def test_higgs_weight_wired_behavior_unchanged(tmp_path) -> None:
    """The precedent's own contract, re-pinned post-wiring: the AUROC branch
    still blocks Weight in `check` (ok=False, out of safe_features) and the
    trainer still refuses it by name."""
    from studio.notebook import check

    rows = _higgs_weight_oracle_rows()
    report = check(rows, target="Label", name="higgs_wave6_check")
    assert "Weight" in report.blocked
    assert "AUROC 0.0" in report.blocked["Weight"]
    assert report.ok is False
    assert "Weight" not in report.safe_features
    manifest = build_split_manifest("higgs_wave6", 1, rows, target="Label")
    with pytest.raises(ValueError, match="Weight"):
        train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["DER_mass_MMC", "Weight"]),
            holdout_ledger=_ledger(tmp_path))


# ---------------------------------------------------------------------------
# (d) the wave-3 datetime-identity (taxi): excluded at intake
# ---------------------------------------------------------------------------


def test_datetime_identity_refused_blocked_and_confirmable(tmp_path) -> None:
    """R12's W3 probe, post-wiring: the wave-3 finding — the same
    findings-only gap as the wave-5 family — now excludes the suspect
    datetime at intake; `check` blocks it (the EARLIER pickup stays safe);
    the confirmed_features hatch keeps the operator's explicit choice
    trainable."""
    from studio.notebook import check

    rows = _taxi_rows()
    manifest = build_split_manifest("taxi_wave6", 1, rows, target="trip_duration")
    with pytest.raises(ValueError) as excinfo:
        train_baseline(rows, manifest, TrainingConfig(
            task="regression", features=["dropoff_datetime", "passenger_count"]),
            holdout_ledger=_ledger(tmp_path))
    assert "excluded by policy" in str(excinfo.value)
    assert "dropoff_datetime" in str(excinfo.value)
    report = check(rows, target="trip_duration", name="taxi_wave6_check")
    assert "dropoff_datetime" in report.blocked
    assert "KC7" in report.blocked["dropoff_datetime"]
    assert "dropoff_datetime" not in report.safe_features
    assert "pickup_datetime" not in report.blocked  # the LATER datetime is the suspect
    # The escape hatch: confirming BOTH datetimes (dropoff for the identity
    # rule, pickup for the identifier-key screen) keeps the operator's
    # explicit choice trainable and byte-identical on replay. (The sealed
    # score is NOT the identity: the encoder one-hots datetime strings into
    # their top-16 levels, so no candidate can rebuild dropoff - pickup
    # exactly — the refusal, not the seal, is what wave 6 changed here.)
    override = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=["pickup_datetime", "dropoff_datetime", "passenger_count"],
        confirmed_features=["pickup_datetime", "dropoff_datetime"]), holdout_ledger=_ledger(tmp_path))
    assert override["selected"]
    verify_training_run(rows, manifest, override)


# ---------------------------------------------------------------------------
# (3) the metadata channel: fed where the manifest's test side is known
# ---------------------------------------------------------------------------


def test_partition_present_columns_measures_the_test_side_schema() -> None:
    """Presence, not keys: every lake row carries every manifest column, so
    the test side's schema is the set of columns with at least one non-null
    value — the in-snapshot shape of KC11's test-CSV-without-Descript.
    Sorted; double-call byte-identical."""
    rows = [
        {"a": 1, "b": None, "c": "", "d": float("nan")},
        {"a": None, "b": 2.0, "c": "x", "d": 7},
        {"a": 3, "b": None, "c": None, "d": None},
    ]
    assert _partition_present_columns(rows) == ["a", "b", "c", "d"]
    assert _partition_present_columns([{"a": None}]) == []
    assert _partition_present_columns([]) == []
    assert _partition_present_columns(rows) == _partition_present_columns(rows)


def test_train_only_channel_fires_when_fed_and_confirmed_lifts() -> None:
    """R12 W2f: no studio caller fed ``test_partition_columns`` — the screen
    was silent in every real flow. Fed, the WARNING fires and its columns
    join the exclusions with the KC11 reason; unfed, the payload stays
    byte-identical to the pre-wave-6 contract (silent); confirmed lifts."""
    rows = _sf_crime_rows()
    declared_test_columns = ["Dates", "DayOfWeek", "PdDistrict"]  # no Descript/Resolution
    payload = harness_payload("wave6_channel_probe", rows, "Category",
                             test_partition_columns=declared_test_columns)
    finding = next(
        f for f in payload.real_data_findings if f.finding_id == "core_stat_train_only_columns"
    )
    assert finding.metric_value["train_only_columns"] == ["Descript", "Resolution"]
    exclusions = leakage_exclusions(payload)
    assert "Resolution" in exclusions
    assert "train-only" in exclusions["Resolution"] and "KC11" in exclusions["Resolution"]
    # The escape hatch covers the train-only branch like the rest of the family.
    assert "Resolution" not in leakage_exclusions(payload, confirmed=["Descript", "Resolution"])
    # Unfed (every pre-wave-6 caller): the screen stays silent — the channel
    # is opt-in metadata, never inferred.
    plain = harness_payload("wave6_channel_plain", rows, "Category")
    assert not any(
        f.finding_id == "core_stat_train_only_columns" for f in plain.real_data_findings
    )


# ---------------------------------------------------------------------------
# (e) the real CLI flow: an SF-Crime-shaped manifest now emits the train-only
# catch (ingest -> check -> split -> train), per the Otto protocol's shape
# ---------------------------------------------------------------------------


def _sf_crime_manifest_rows(n: int = 600) -> list[dict[str, Any]]:
    """The KC11 in-snapshot shape: the January side carries Descript/Resolution,
    the April side (the manifest's test partition) does not — the lake's CSV
    round-trip renders those cells None, exactly a test CSV without them.
    n=600 (fit side 360 rows): R12 measured that at 60 fit rows LightGBM's
    min_data_in_leaf makes no splits and the inner oracle cannot ride."""
    base = _sf_crime_rows(n)
    rows: list[dict[str, Any]] = []
    train_rows = n - n // 5  # the time-ordered split puts the last fifth in test
    for i, row in enumerate(base):
        is_test = i >= train_rows
        offset = i - train_rows if is_test else i
        row["Dates"] = (f"2014-04-15 {offset // 60:02d}:{offset % 60:02d}:00" if is_test
                        else f"2014-01-15 {offset // 60:02d}:{offset % 60:02d}:00")
        if is_test:
            row["Descript"] = None
            row["Resolution"] = None
        rows.append(row)
    return rows


def test_cli_train_flow_emits_the_train_only_catch(tmp_path, capsys) -> None:
    """R12 W2f's real-flow gap closed end-to-end: the manifest's test side is
    declared by `prep split`, `train_baseline` feeds the channel from it, and
    the real CLI train REFUSES naming Descript+Resolution (exit 1) — silent
    in every real flow pre-wave-6. `check` blocks the label-map oracle; the
    confirmed_features config trains (exit 0); the honest config seals the
    prior-level logloss the oracle used to collapse."""
    pytest.importorskip("lightgbm")
    from studio.cli import main

    rows = _sf_crime_manifest_rows()
    rows_json = tmp_path / "sf_rows.json"
    rows_json.write_text(json.dumps(rows), encoding="utf-8")
    root = tmp_path / "lake"

    assert main(["ingest", "--name", "sfwave6_cli", "--rows-json", str(rows_json),
                "--target", "Category", "--root", str(root)]) == 0
    capsys.readouterr()  # drain the ingest receipt; only the check JSON is parsed below
    # check: the label-map critical now JOINS blocked (R12 measured blocked={}
    # on this shape while the critical led the issues list).
    assert main(["check", "--name", "sfwave6_cli", "--target", "Category",
                 "--json", "--root", str(root)]) == 2
    checked = json.loads(capsys.readouterr().out)
    assert "Descript" in checked["blocked"]
    assert "Descript" not in checked["safe_features"]
    # split: the time-ordered manifest declares the April side as test.
    manifest_path = tmp_path / "sf_manifest.json"
    assert main(["prep", "split", "sfwave6_cli", "--version", "1", "--target", "Category",
                 "--time-column", "Dates", "--cutoff", "2014-02-01 00:00:00",
                 "--output", str(manifest_path), "--root", str(root)]) == 0
    capsys.readouterr()  # drain split warnings; the refusal's stderr is read next
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["test_indices"]) == 120
    assert len(manifest["train_indices"]) == 480

    leak_config = tmp_path / "sf_leak_config.json"
    leak_config.write_text(json.dumps({
        "task": "classification", "budget_seconds": 300,
        "features": ["DayOfWeek", "PdDistrict", "Descript", "Resolution"],
    }), encoding="utf-8")
    # the real flow emits the catch: exit 1, both train-only columns named.
    assert main(["train", "sfwave6_cli", "--manifest", str(manifest_path),
                "--config", str(leak_config), "--root", str(root)]) == 1
    stderr = capsys.readouterr().err
    assert "excluded by policy" in stderr
    assert "Descript" in stderr and "Resolution" in stderr

    # the escape hatch: the confirmed config trains (the operator's choice).
    confirmed_config = tmp_path / "sf_confirmed_config.json"
    confirmed_config.write_text(json.dumps({
        "task": "classification", "boosting": True, "budget_seconds": 300,
        "features": ["DayOfWeek", "PdDistrict", "Descript"],
        "confirmed_features": ["Descript"],
    }), encoding="utf-8")
    confirmed_run = tmp_path / "sf_confirmed_run.json"
    assert main(["train", "sfwave6_cli", "--manifest", str(manifest_path),
                 "--config", str(confirmed_config), "--output", str(confirmed_run),
                 "--root", str(root)]) == 0
    oracle = json.loads(confirmed_run.read_text(encoding="utf-8"))
    assert oracle["selected"] == "lightgbm"  # the inner oracle rides, by explicit choice

    # the honest config (no oracle, no train-only column) seals the
    # prior-level logloss — restored. (The confirmed run's SEALED score is
    # not comparable: its test partition has no Descript cells at all — the
    # train-only shape's own lesson — so the contrast lives at the inner
    # level, pinned in the Descript contrast test above.)
    honest_config = tmp_path / "sf_honest_config.json"
    honest_config.write_text(json.dumps({
        "task": "classification", "boosting": True, "budget_seconds": 300,
        "features": ["DayOfWeek", "PdDistrict"],
    }), encoding="utf-8")
    honest_run = tmp_path / "sf_honest_run.json"
    assert main(["train", "sfwave6_cli", "--manifest", str(manifest_path),
                 "--config", str(honest_config), "--output", str(honest_run),
                 "--root", str(root)]) == 0
    honest = json.loads(honest_run.read_text(encoding="utf-8"))
    assert honest["test"]["scores"]["logloss"] > 1.0  # the prior band, not the oracle
