"""Wave 0 ML-eval batch: sealed-test-partition consultation metering (holdout ledger).

Every scoring of the sealed test partition is recorded with a reason tag
("pure evidence, zero config" holdout-access metering): train_final_scoring,
verify_replay and monitor_rescore consults are each legitimate in isolation,
but a growing train_final_scoring count for one manifest means models were
fitted again after earlier test scores were visible — only that
selection-after-score pattern draws a caution.
"""

from __future__ import annotations

from typing import Any

from libs.harness_core.training_split import build_split_manifest
from studio.datalake import DataLake
from studio.holdout_ledger import consultation_count, consultation_reasons, record_consultation
from studio.monitor import monitor_model
from studio.trainer import TrainingConfig, train_baseline, verify_training_run


def _rows_for(count: int = 80) -> list[dict[str, Any]]:
    return [
        {"event_day": f"2026-01-{index // 4 + 1:02d}", "measurement": index % 10 + index / 1000,
         "segment": ("a", "b")[index % 2], "noise": (index * 29) % 17,
         "outcome": int((index % 10 >= 5) != (index % 7 == 0))}
        for index in range(count)
    ]


def _manifest_and_config(rows: list[dict[str, Any]]):
    manifest = build_split_manifest("metered", 1, rows, target="outcome", time_column="event_day")
    config = TrainingConfig(task="classification", features=["measurement", "segment"])
    return manifest, config


def test_ledger_counts_consultations_with_reason_tags(tmp_path) -> None:
    ledger = tmp_path / "ledger.sqlite"
    assert consultation_count("manifest-a", path=ledger) == 0
    assert record_consultation("manifest-a", "train_final_scoring", path=ledger) == 1
    assert record_consultation("manifest-a", "verify_replay", path=ledger) == 2
    assert record_consultation("manifest-a", "monitor_rescore", path=ledger) == 3
    assert record_consultation("manifest-a", "verify_replay", path=ledger) == 4
    assert consultation_count("manifest-a", path=ledger) == 4
    assert consultation_reasons("manifest-a", path=ledger) == {
        "monitor_rescore": 1, "train_final_scoring": 1, "verify_replay": 2}
    # Keyed by manifest: other manifests are untouched.
    assert consultation_count("manifest-b", path=ledger) == 0
    assert consultation_reasons("manifest-b", path=ledger) == {}


def test_train_verify_monitor_verify_sequence_is_metered_and_replays(tmp_path) -> None:
    ledger = tmp_path / "ledger.sqlite"
    lake = DataLake(tmp_path / "lake")
    lake.register_rows("metered", _rows_for())
    rows = lake.get_snapshot_rows("metered", 1)
    manifest, config = _manifest_and_config(rows)

    report = train_baseline(rows, manifest, config, holdout_ledger=ledger)
    assert report["test_consultations"] == 1
    assert report["test_consultation_reasons"] == {"train_final_scoring": 1}

    verify_training_run(rows, manifest, report, holdout_ledger=ledger)

    lake.save_version("metered", [dict(row) for row in rows])
    result = monitor_model(lake, manifest, report, candidate_version=2, holdout_ledger=ledger)
    assert result["status"] == "monitored"
    assert result["test_consultations"] == 3  # the internal verify replay is part of this consult

    verify_training_run(rows, manifest, report, holdout_ledger=ledger)

    assert consultation_count(manifest.manifest_hash, path=ledger) == 4
    assert consultation_reasons(manifest.manifest_hash, path=ledger) == {
        "monitor_rescore": 1, "train_final_scoring": 1, "verify_replay": 2}

    # Determinism: replaying the identical sequence into a fresh ledger reproduces the count.
    fresh = tmp_path / "replay.sqlite"
    replay_report = train_baseline(rows, manifest, config, holdout_ledger=fresh)
    verify_training_run(rows, manifest, replay_report, holdout_ledger=fresh)
    monitor_model(lake, manifest, replay_report, candidate_version=2, holdout_ledger=fresh)
    verify_training_run(rows, manifest, replay_report, holdout_ledger=fresh)
    assert consultation_count(manifest.manifest_hash, path=fresh) == 4
    assert consultation_reasons(manifest.manifest_hash, path=fresh) == {
        "monitor_rescore": 1, "train_final_scoring": 1, "verify_replay": 2}


def test_repeated_final_scoring_of_one_manifest_draws_the_caution(tmp_path) -> None:
    ledger = tmp_path / "ledger.sqlite"
    rows = _rows_for()
    manifest, config = _manifest_and_config(rows)

    first = train_baseline(rows, manifest, config, holdout_ledger=ledger)
    assert first["test_consultations"] == 1
    assert not any("sealed test partition" in warning for warning in first["warnings"])

    second = train_baseline(rows, manifest, config, holdout_ledger=ledger)
    assert second["test_consultations"] == 2
    assert second["test_consultation_reasons"] == {"train_final_scoring": 2}
    assert any("sealed test partition" in warning and "train_final_scoring=2" in warning
               for warning in second["warnings"])

    # Verification consults are legitimate and never draw the caution by themselves.
    verify_training_run(rows, manifest, second, holdout_ledger=ledger)
    third = train_baseline(rows, manifest, config, holdout_ledger=ledger)
    assert third["test_consultations"] == 4  # three trainings + one verify replay
    assert any("train_final_scoring=3" in warning for warning in third["warnings"])
