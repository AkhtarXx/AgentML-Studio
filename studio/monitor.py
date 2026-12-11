"""Model monitoring against a pinned training report and a later lake version."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from studio.data_quality import ColumnPolicy, DriftPolicy, compare_versions
from studio.holdout_ledger import MONITOR_RESCORE, consultation_reasons, record_consultation
from studio.trainer import Feature, TrainingConfig, _partition_predictions, _target, scores, verify_training_run


def monitor_model(lake, manifest, report, *, candidate_version, drift_threshold=.25, calibration_delta=.05,
                  holdout_ledger: str | Path | None = None):
    """Compare prediction distributions and observed outcome metrics without refitting."""
    if candidate_version <= manifest.version:
        raise ValueError("monitoring requires a later dataset version")
    if not np.isfinite(drift_threshold) or not 0 < drift_threshold or not 0 < calibration_delta <= 1:
        raise ValueError("monitoring thresholds must be positive and calibration delta at most one")
    rows = lake.get_snapshot_rows(manifest.dataset, manifest.version)
    candidate = lake.get_snapshot_rows(manifest.dataset, candidate_version)
    if not candidate:
        raise ValueError("monitoring requires a nonempty candidate version")
    # The internal replay verification is part of this entry point's single
    # monitor_rescore consult, so it is not metered separately.
    verify_warnings = verify_training_run(rows, manifest, report,
                                          holdout_ledger=holdout_ledger, meter_replay=False)
    config = TrainingConfig.model_validate(report["config"])
    artifact = report["artifact"]
    needed = set(config.features)
    for entry in artifact.get("derived", []):
        needed.update(entry["columns"])
        if entry["operation"] == "lag":
            needed.update(filter(None, (manifest.time_column, manifest.group_column)))
    missing_columns = needed.difference(candidate[0])
    if missing_columns:
        return {"status": "blocked", "missing_features": sorted(missing_columns),
                "manifest_hash": manifest.manifest_hash, "candidate_version": candidate_version}
    historical = [rows[index] for index in manifest.train_indices]
    if artifact.get("kind") == "constant":
        predicted = np.full(len(candidate), artifact["value"])
    else:
        derived = [Feature.model_validate(entry) for entry in artifact["derived"]]
        predicted = _partition_predictions(candidate, historical, manifest, config, derived, artifact["model"], artifact["encoder"])
    reference = np.array(report["test"]["predictions"])
    if config.task == "classification":
        cuts = np.linspace(0, 1, 11)[1:-1]
    else:
        cuts = np.unique(np.quantile(reference, np.linspace(0, 1, 11)[1:-1]))
    bins = len(cuts) + 1

    def shares(values):
        counts = np.bincount(np.searchsorted(cuts, values, side="right"), minlength=bins)
        return (counts + .5) / (len(values) + .5 * bins)

    before, after = shares(reference), shares(predicted)
    psi = float(np.sum((after - before) * np.log(after / before)))
    alerts = ["prediction_drift"] if psi > drift_threshold else []
    observed = [index for index, row in enumerate(candidate) if row.get(manifest.target) not in (None, "")]
    outcome_status = "unavailable"
    metrics = None
    if observed:
        try:
            actual, _ = _target([candidate[index] for index in observed], manifest.target, config.task, report["classes"])
        except ValueError:
            outcome_status = "incompatible"
            alerts.append("outcome_schema")
        else:
            metrics = scores(actual, predicted[observed], config.task)
            outcome_status = "observed" if len(observed) == len(candidate) else "partially_observed"
            if config.task == "classification" and metrics["ece"] - report["test"]["scores"]["ece"] > calibration_delta:
                alerts.append("calibration_drift")
    # Holdout metering: rescoring against the sealed reference predictions is
    # one consult of the pinned run's evidence, tagged for the audit surface.
    consultations = record_consultation(manifest.manifest_hash, MONITOR_RESCORE, path=holdout_ledger)
    return {
        "status": "monitored", "manifest_hash": manifest.manifest_hash, "candidate_version": candidate_version,
        "candidate_rows": len(candidate), "reference_predictions": len(reference),
        "prediction_psi": psi, "thresholds": {"prediction_psi": drift_threshold, "ece_delta": calibration_delta},
        "outcomes": {"status": outcome_status, "support": len(observed), "scores": metrics},
        "test_consultations": consultations,
        "test_consultation_reasons": consultation_reasons(manifest.manifest_hash, path=holdout_ledger),
        "verify_warnings": verify_warnings,
        "alerts": alerts,
        "data_drift": compare_versions(lake, manifest.dataset, reference_version=manifest.version,
                                       candidate_version=candidate_version, policy=DriftPolicy(
                                           columns={manifest.target: ColumnPolicy(role="target", required=False)},
                                       )),
    }
