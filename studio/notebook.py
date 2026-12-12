"""One-line guardrails for notebooks and scripts: no lake, no CLI.

    from studio import check, split

    report = check(df, target="default", group="customer_id")
    report                      # rich summary in Jupyter
    X = df[report.safe_features]
    train, test = split(df, target="default", group="customer_id")
    model = fit(df, target="default", group="customer_id")   # guarded baseline, safe features
    model.scores; model.predict(new_df); model.save("model.json")

``check`` runs the same harness, value-based leakage screens and exclusion rules that
``train`` enforces, so a column it blocks is one training would refuse. ``split`` returns
leakage-safe partitions of the caller's own data (DataFrame in, DataFrames out).
"""

from __future__ import annotations

import html
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from libs.harness_core.training_split import build_split_manifest, entity_overlap_warning, split_warnings

#: Rows analysed per check; large frames are sampled evenly across their full range.
SAMPLE_ROWS = 50_000
_SEVERITY_ORDER = {"blocker": 0, "critical": 1, "warning": 2}


def _records(data: Any, limit: int | None) -> tuple[list[dict[str, Any]], int]:
    """(rows to analyse, total rows) from a DataFrame, list of dicts or a CSV/TSV/ZIP path."""
    if isinstance(data, (str, Path)):
        from libs.harness_core.tabular_io import iter_rows

        _, stream, _ = iter_rows(str(data))
        rows = list(stream)  # shortcut: reads the file once in full; use the lake for files > RAM
    elif hasattr(data, "to_dict") and hasattr(data, "columns"):
        total = len(data)
        if limit and total > limit:
            data = data.iloc[:: -(-total // limit)]
        frame = data.astype(object).where(data.notna(), None)
        return frame.to_dict("records"), total
    elif isinstance(data, list) and all(isinstance(row, dict) for row in data):
        rows = data
    else:
        raise TypeError("data must be a pandas DataFrame, a list of dict rows, or a path to a CSV/TSV/ZIP file")
    total = len(rows)
    if limit and total > limit:
        rows = rows[:: -(-total // limit)]
    return rows, total


@dataclass
class CheckReport:
    dataset: str
    target: str | None
    industry: str
    total_rows: int
    analysed_rows: int
    columns: list[str]
    blocked: dict[str, str]
    identifiers: list[str]
    entity_column: str | None
    issues: list[dict[str, Any]] = field(default_factory=list)
    split_advice: str = ""

    @property
    def safe_features(self) -> list[str]:
        """Columns a model may use: not the label, not blocked, not identifiers or split keys."""
        skip = set(self.blocked) | set(self.identifiers) | {self.target, self.entity_column}
        return [column for column in self.columns if column not in skip]

    @property
    def ok(self) -> bool:
        """False when anything blocks modelling (a leak, a protected attribute, a blocker gate)."""
        return not self.blocked and not any(issue["severity"] == "blocker" for issue in self.issues)

    def raise_for_blockers(self) -> CheckReport:
        if not self.ok:
            problems = [f"{column}: {reason}" for column, reason in self.blocked.items()]
            problems += [f"{i['id']}: {i['title']}" for i in self.issues if i["severity"] == "blocker"]
            raise ValueError("data check failed:\n  " + "\n  ".join(problems))
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset, "target": self.target, "industry": self.industry,
            "total_rows": self.total_rows, "analysed_rows": self.analysed_rows, "ok": self.ok,
            "blocked": self.blocked, "identifiers": self.identifiers, "entity_column": self.entity_column,
            "safe_features": self.safe_features, "split_advice": self.split_advice, "issues": self.issues,
        }

    def __str__(self) -> str:
        sampled = f" (checked {self.analysed_rows:,})" if self.analysed_rows < self.total_rows else ""
        lines = [f"{'OK' if self.ok else 'BLOCKED'} - {self.dataset}: {self.total_rows:,} rows{sampled}, "
                 f"target={self.target!r}, domain={self.industry}"]
        if self.blocked:
            lines.append("Do not use:")
            lines += [f"  - {column}: {reason}" for column, reason in self.blocked.items()]
        lines.append(f"Safe features ({len(self.safe_features)}): {', '.join(self.safe_features) or '-'}")
        if self.split_advice:
            lines.append(f"Split: {self.split_advice}")
        for issue in self.issues[:12]:
            columns = f" [{', '.join(issue['columns'][:4])}]" if issue["columns"] else ""
            lines.append(f"  {issue['severity'].upper():8} {issue['id']}: {issue['title']}{columns}")
        if len(self.issues) > 12:
            lines.append(f"  ... {len(self.issues) - 12} more (report.issues)")
        return "\n".join(lines)

    __repr__ = __str__

    def _repr_html_(self) -> str:
        e = html.escape
        colour = "#1a7f37" if self.ok else "#cf222e"
        blocked = "".join(f"<tr><td><code>{e(c)}</code></td><td>{e(r)}</td></tr>" for c, r in self.blocked.items())
        issues = "".join(
            f"<tr><td>{e(i['severity'])}</td><td><code>{e(i['id'])}</code></td><td>{e(i['title'])}</td>"
            f"<td>{e(', '.join(i['columns'][:4]))}</td></tr>" for i in self.issues[:15])
        sampled = f" (checked {self.analysed_rows:,})" if self.analysed_rows < self.total_rows else ""
        return (
            f"<div><b style='color:{colour}'>{'OK' if self.ok else 'BLOCKED'}</b> "
            f"{e(self.dataset)}: {self.total_rows:,} rows{sampled}, target <code>{e(str(self.target))}</code>, "
            f"domain {e(self.industry)}"
            + (f"<p><b>Do not use</b></p><table>{blocked}</table>" if blocked else "")
            + f"<p><b>Safe features</b>: {e(', '.join(self.safe_features)) or '-'}</p>"
            + (f"<p><b>Split</b>: {e(self.split_advice)}</p>" if self.split_advice else "")
            + (f"<table><tr><th>severity</th><th>id</th><th>issue</th><th>columns</th></tr>{issues}</table>"
               if issues else "")
            + "</div>"
        )


def check(data: Any, target: str | None = None, *, group: str | None = None, time: str | None = None,
          name: str = "data", sample_rows: int | None = SAMPLE_ROWS) -> CheckReport:
    """Leakage, fairness, split and quality check of a dataset; returns safe features to model on."""
    from studio.trainer import harness_payload, leakage_exclusions

    rows, total = _records(data, sample_rows)
    if not rows:
        raise ValueError("no rows to check")
    columns = list(rows[0].keys())
    if target is not None and target not in columns:
        raise ValueError(f"target {target!r} is not a column; columns are {columns[:20]}")
    payload = harness_payload(name, rows, target) if target else _unlabelled_payload(name, rows)
    blocked = leakage_exclusions(payload)
    blocked.pop(target, None)
    profile = payload.dataset_profile
    identifiers = [c.name for c in profile.columns
                   if (c.dtype == "identifier" or "identifier" in c.semantic_tags) and c.name != target]
    panel = next((f for f in payload.real_data_findings if f.finding_id == "core_stat_entity_panel_split_risk"), None)
    # A real entity (customer, account) has many values; a 0/1 flag whose name contains "id" is not one.
    records = (panel.metric_value.get("entity_columns") or []) if panel else []
    distinct = {rec["column"]: len({str(row.get(rec["column"])) for row in rows}) for rec in records}
    textual = {c: any(isinstance(row.get(c), str) for row in rows[:200]) for c in distinct}
    # An entity names *who* (text ids like customer_id), not *how much* (a float that merely has "id"
    # in its name); among those, most distinct values wins.
    candidate = max((c for c, d in distinct.items() if d >= 20), key=lambda c: (textual[c], distinct[c]),
                    default=None)
    entity = group or candidate

    issues = [
        {"severity": gate.severity, "id": gate.gate_id, "title": gate.details[:200],
         "columns": list(gate.affected_columns)}
        for gate in payload.gate_results if not gate.passed and gate.severity in ("blocker", "warning")
    ] + [
        {"severity": finding.severity, "id": finding.finding_id, "title": finding.title,
         "columns": list(finding.affected_columns), "action": finding.recommended_action[:300]}
        for finding in payload.real_data_findings if finding.severity in ("critical", "warning")
    ]
    issues.sort(key=lambda issue: _SEVERITY_ORDER.get(issue["severity"], 3))

    # Fix wave 4 (R11 §4.2 / §6 item 2, KC4 HHP 3.3): a CRITICAL pinned-target
    # null-share finding is the ONE finding wired into the exit path — a
    # >50%-null target is unusable for training, not merely noisy (KC4's
    # log(x)-destroyed DaysInHospital ran `check` green at 64,269/76,038 NULL),
    # so it joins `blocked` and `report.ok` goes False -> CLI exit 2. The
    # scoping is deliberate: every OTHER finding keeps the findings-only
    # contract (reported in `issues`, never flipping `ok`), and the warning
    # tier (20-50% null) of this very screen stays findings-only too.
    if target is not None:
        destroyed = next(
            (
                finding for finding in payload.real_data_findings
                if finding.finding_id == "core_stat_target_null_share"
                and finding.severity == "critical"
                and target in (finding.affected_columns or [])
            ),
            None,
        )
        if destroyed is not None:
            # [:300] matches the issues field's action cap so the remedy
            # (log1p / re-register the pre-transform version) stays readable.
            blocked[target] = (
                f"core_stat_target_null_share: {destroyed.recommended_action[:300]}"
            )

    advice = []
    if entity:
        advice.append(f"group by {entity!r} so no entity is in both train and test")
    if time:
        advice.append(f"test on the latest {time!r} values (out-of-time)")
    return CheckReport(
        dataset=name, target=target, industry=payload.industry.value, total_rows=total,
        analysed_rows=len(rows), columns=columns, blocked=blocked, identifiers=identifiers,
        entity_column=entity if entity in columns else None, issues=issues, split_advice="; ".join(advice),
    )


def _unlabelled_payload(name: str, rows: list[dict[str, Any]]):
    from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest

    request = OrchestrationRequest(dataset_name=name, rows=rows, include_secondary_perspectives=False)
    return HarnessOrchestrator().orchestrate(request).primary_harness


def split(data: Any, target: str, *, group: str | None = None, time: str | None = None,
          test_fraction: float = 0.2, seed: int = 0) -> tuple[Any, Any]:
    """Leakage-safe train/test split of the caller's data, returned in the same type (DataFrame or rows).

    Rows whose group spans the time cutoff, or that lack a valid key, go to neither side.
    """
    rows, _ = _records(data, None)
    manifest = build_split_manifest("data", 1, rows, target=target, test_fraction=test_fraction,
                                    seed=seed, group_column=group, time_column=time)
    for message in [*split_warnings(manifest), *entity_overlap_warning(rows, "data", group)]:
        warnings.warn(message, stacklevel=2)
    if hasattr(data, "iloc"):
        return data.iloc[manifest.train_indices], data.iloc[manifest.test_indices]
    return [rows[i] for i in manifest.train_indices], [rows[i] for i in manifest.test_indices]


@dataclass
class TrainedModel:
    """A guarded baseline from :func:`fit`: held-out scores plus a model you can apply and save."""

    report: dict[str, Any]
    features: list[str]
    target: str

    @property
    def scores(self) -> dict[str, float]:
        return self.report["test"]["scores"]

    @property
    def selected(self) -> str:
        return self.report["selected"]

    @property
    def warnings(self) -> list[str]:
        return self.report.get("warnings", [])

    def predict(self, data: Any) -> Any:
        """Positive-class probability (classification) or value (regression) for each row."""
        from studio.trainer import predict_with_report

        rows, _ = _records(data, None)
        values = predict_with_report(self.report, rows)
        if hasattr(data, "iloc"):  # a DataFrame (lists also have .index)
            import pandas as pd

            return pd.Series(values, index=data.index, name=f"predicted_{self.target}")
        return values

    def save(self, path: str | Path) -> Path:
        import json

        path = Path(path)
        payload = {"target": self.target, "features": self.features,
                   "report": {**self.report, "test": {**self.report["test"], "predictions": []}}}
        path.write_text(json.dumps(payload, default=str), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> TrainedModel:
        import json

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(report=payload["report"], features=payload["features"], target=payload["target"])

    def importance(self, data: Any, *, n_repeats: int = 5, seed: int = 0) -> list[dict[str, Any]]:
        """Permutation importance on held-out rows (with the target): score drop when one feature is shuffled.

        Correlated features share credit, so both can look unimportant (scikit-learn docs).
        Use rows the model did not train on.
        """
        import numpy as np

        from studio.trainer import scores

        rows, _ = _records(data, None)
        task = self.report["config"]["task"]
        labels = self.report.get("classes") or []
        if task == "classification":
            positive = str(labels[-1]) if labels else "1"
            y = np.array([1.0 if str(r.get(self.target)) == positive else 0.0 for r in rows])
            metric, sign = "auc", 1.0
        else:
            y = np.array([float(r.get(self.target)) for r in rows])
            metric, sign = "mae", -1.0
        rng = np.random.default_rng(seed)
        result = []
        fast = _feature_blocks(self.report)
        if fast is not None:
            # Build the design matrix once; permuting a feature = permuting its block of columns.
            from studio.trainer import _matrix, _predict

            artifact, blocks = fast
            # Fix wave 3 (KC5 §3.7): native-categorical lightgbm artifacts
            # carry their code-column stamp; the importance matrix must use
            # the same native layout the model was fitted on.
            matrix = _matrix(rows, artifact["encoder"], self.report["config"].get("sentinels", []),
                             native=bool(artifact["model"].get("categorical")))
            base = scores(y, _predict(matrix, artifact["model"]), task)[metric]
            for feature in self.features:
                columns = blocks[feature]
                drops = []
                for _ in range(n_repeats):
                    permuted = matrix.copy()
                    permuted[:, columns] = matrix[rng.permutation(len(matrix))][:, columns]
                    drops.append(sign * (base - scores(y, _predict(permuted, artifact["model"]), task)[metric]))
                result.append({"feature": feature, "importance": round(float(np.mean(drops)), 5),
                               "std": round(float(np.std(drops)), 5), "metric": metric})
            return sorted(result, key=lambda item: -item["importance"])
        base = scores(y, np.array(self.predict(rows)), task)[metric]
        for feature in self.features:
            drops = []
            column = [r.get(feature) for r in rows]
            for _ in range(n_repeats):
                shuffled = list(rng.permutation(np.array(column, dtype=object)))
                permuted = [{**r, feature: v} for r, v in zip(rows, shuffled)]
                drops.append(sign * (base - scores(y, np.array(self.predict(permuted)), task)[metric]))
            result.append({"feature": feature, "importance": round(float(np.mean(drops)), 5),
                           "std": round(float(np.std(drops)), 5), "metric": metric})
        return sorted(result, key=lambda item: -item["importance"])

    def log_mlflow(self, run_name: str | None = None) -> str:
        """Log this model's config, held-out scores, guardrail warnings and artifact to MLflow.

        Uses the caller's MLflow setup (MLFLOW_TRACKING_URI / active experiment); returns the run id.
        """
        try:
            import mlflow
        except ImportError:
            raise ValueError("MLflow is not installed: pip install mlflow") from None
        config = self.report["config"]
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags({"agentml.selected": self.selected, "agentml.industry": self.report.get("industry"),
                             "agentml.manifest_hash": self.report.get("manifest_hash")})
            mlflow.log_params({"task": config["task"], "target": self.target, "features": ",".join(self.features),
                               "boosting": config.get("boosting"), "test_rows": self.report["test"]["support"]})
            mlflow.log_metrics({f"test_{k}": float(v) for k, v in self.scores.items() if isinstance(v, (int, float))})
            mlflow.log_dict({"target": self.target, "features": self.features, "warnings": self.warnings,
                             "report": {**self.report, "test": {**self.report["test"], "predictions": []}}},
                            "agentml_model.json")
            return run.info.run_id

    def __repr__(self) -> str:
        shown = ", ".join(f"{k}={v:.4f}" for k, v in self.scores.items() if isinstance(v, float))
        notes = f"; warnings: {self.warnings}" if self.warnings else ""
        return f"TrainedModel({self.selected} on {len(self.features)} features: {shown}{notes})"


def fit(data: Any, target: str, *, features: list[str] | None = None, group: str | None = None,
        time: str | None = None, task: str | None = None, boosting: bool = False,
        budget_seconds: float = 60, test_fraction: float = 0.2, seed: int = 0,
        confirmed_features: list[str] | None = None) -> TrainedModel:
    """Train guarded baselines with a leakage-safe split; features default to check().safe_features."""
    from studio.trainer import TrainingConfig, train_baseline

    rows, _ = _records(data, None)
    if features is None:
        report = check(data, target=target, group=group, time=time)
        features = [f for f in report.safe_features if f not in {group, time}]
        group = group or report.entity_column
    if not features:
        raise ValueError("no usable features: every column is blocked, an identifier or a split key")
    if task is None:
        labels = {row.get(target) for row in rows if row.get(target) not in (None, "")}
        task = "classification" if len(labels) <= 2 else "regression"
    manifest = build_split_manifest("data", 1, rows, target=target, test_fraction=test_fraction,
                                    seed=seed, group_column=group, time_column=time)
    # confirmed_features: strong features you know exist at prediction time (skips the value screen only).
    config = TrainingConfig(task=task, features=features, boosting=boosting, budget_seconds=budget_seconds,
                            confirmed_features=list(confirmed_features or []))
    result = train_baseline(rows, manifest, config)
    for message in result.get("warnings", []):
        warnings.warn(message, stacklevel=2)
    return TrainedModel(report=result, features=features, target=target)


def _feature_blocks(report: dict[str, Any]) -> tuple[dict, dict[str, list[int]]] | None:
    """Design-matrix columns owned by each feature (intercept first; per feature a missing flag
    plus one numeric column or one column per category), or None for models that derive features."""
    artifact = report.get("artifact") or {}
    if artifact.get("kind") == "constant" or artifact.get("derived") or "encoder" not in artifact:
        return None
    if any(info.get("kind") not in ("numeric", "categorical") for info in artifact["encoder"].values()):
        return None  # unknown column layout: use the row-level path
    # Fix wave 3 (KC5 §3.7): native-categorical lightgbm artifacts carry the
    # code-column stamp — their categorical blocks are (code, flag) pairs,
    # not one-hot dummy spans.
    native = bool(artifact.get("model", {}).get("categorical"))
    blocks, offset = {}, 1
    for column, info in artifact["encoder"].items():
        if info["kind"] == "numeric":
            width = 2
        elif native and "codes" in info:
            width = 2
        else:
            width = 1 + len(info.get("categories", []))
        blocks[column] = list(range(offset, offset + width))
        offset += width
    return artifact, blocks
