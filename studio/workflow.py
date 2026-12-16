"""Run typed, bounded data-analysis plans over the Studio tool surface."""

from __future__ import annotations

import hashlib
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.training_split import SplitManifest, build_split_manifest, verify_split_manifest
from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest
from studio.datalake import DataLake
from studio.lineage import canonical_json
from studio.trainer import TrainingConfig, train_baseline, verify_training_run
from studio.trainer import resolve_default_budget


class Objective(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: Literal["audit", "predict"]
    target: str | None = None
    group_column: str | None = None
    time_column: str | None = None
    cutoff: str | None = None
    test_fraction: float = Field(default=.2, gt=0, lt=1)
    seed: int = 0
    training: TrainingConfig | None = None


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    action: Literal["profile", "split", "train", "verify"]
    depends_on: list[str] = Field(default_factory=list)


class Workflow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objective: Objective
    steps: list[PlanStep] = Field(default_factory=list, max_length=32)
    max_steps: int = Field(default=8, ge=1, le=32)
    seconds: float = Field(default=30., gt=0, le=3600)


def _order(steps):
    pending = {item.id: item for item in steps}
    if len(pending) != len(steps):
        raise ValueError("plan IDs must be unique")
    if any(dep not in pending for item in steps for dep in item.depends_on):
        raise ValueError("plan dependency does not exist")
    ordering = []
    done = set()
    while pending:
        ready = next((item for item in pending.values() if done.issuperset(item.depends_on)), None)
        if ready is None:
            raise ValueError("plan contains a dependency cycle")
        ordering.append(ready)
        done.add(ready.id)
        del pending[ready.id]
    return ordering


def _default_steps(task):
    profile = PlanStep(id="profile", action="profile")
    if task == "audit":
        return [profile]
    return [
        profile, PlanStep(id="split", action="split", depends_on=["profile"]),
        PlanStep(id="train", action="train", depends_on=["split"]),
        PlanStep(id="verify", action="verify", depends_on=["split", "train"]),
    ]


def _digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def run_workflow(lake: DataLake, dataset, version, workflow: Workflow):
    """Execute in dependency order, attaching verifiable evidence to each stage."""
    deadline = time.monotonic() + workflow.seconds
    rows = lake.get_snapshot_rows(dataset, version)
    if not rows:
        raise ValueError("workflow requires a nonempty snapshot")
    objective = workflow.objective
    if objective.task == "predict" and (not objective.target or objective.training is None):
        return {"status": "needs_input", "clarification": "Which target, model task and available features should be used?",
                "dataset": dataset, "version": version, "attempts": [], "artifacts": {}}
    steps = _order(workflow.steps or _default_steps(objective.task))
    by_id = {step.id: step for step in steps}
    required = {"train": {"split"}, "verify": {"split", "train"}}
    for step in steps:
        actual = [by_id[item].action for item in step.depends_on]
        if step.action in required and any(actual.count(action) != 1 for action in required[step.action]):
            raise ValueError(f"step {step.id!r} needs exactly one dependency for each of {sorted(required[step.action])}")
        if objective.task == "audit" and step.action != "profile":
            raise ValueError("audit objectives only support profiling")
    artifacts = {}
    attempts = []
    successes = set()
    for step in steps:
        previous = attempts[-1]["entry_hash"] if attempts else None
        attempt = {"step": step.id, "action": step.action, "previous_hash": previous,
                   "inputs": {name: _digest(artifacts[name]) for name in step.depends_on if name in artifacts}}
        if len(attempts) >= workflow.max_steps or time.monotonic() >= deadline:
            attempt["status"] = "budget_exhausted"
        elif not successes.issuperset(step.depends_on):
            attempt["status"] = "dependency_failed"
        else:
            try:
                deps = {by_id[name].action: artifacts[name] for name in step.depends_on}
                match step.action:
                    case "profile":
                        result = HarnessOrchestrator().orchestrate(OrchestrationRequest(dataset_name=dataset, rows=rows))
                        output = {"rows": result.routing_decision.profile.row_count,
                                  "industry": result.primary_harness.industry.value,
                                  "failed_gates": [g.gate_id for g in result.primary_harness.gate_results if not g.passed]}
                    case "split":
                        manifest = build_split_manifest(
                            dataset, version, rows, target=objective.target, group_column=objective.group_column,
                            time_column=objective.time_column, cutoff=objective.cutoff, seed=objective.seed,
                            test_fraction=objective.test_fraction,
                        )
                        verify_split_manifest(manifest, rows, dataset=dataset, version=version)
                        output = manifest.model_dump(mode="json")
                    case "train":
                        manifest = SplitManifest.model_validate(deps["split"])
                        # Wave 12 (B2): an unset training budget resolves to
                        # the trainer's row-scaled ladder BEFORE the workflow's
                        # own wall-clock cap applies (a None budget would crash
                        # the min(); the ladder is the same default
                        # train_baseline itself resolves).
                        training = resolve_default_budget(objective.training, len(rows))
                        config = training.model_copy(update={
                            "budget_seconds": min(training.budget_seconds, max(.001, deadline-time.monotonic())),
                        })
                        output = train_baseline(rows, manifest, config)
                    case "verify":
                        manifest = SplitManifest.model_validate(deps["split"])
                        verify_training_run(rows, manifest, deps["train"])
                        output = {"verified": True, "manifest_hash": manifest.manifest_hash}
                artifacts[step.id] = output
                attempt.update(status="verified", output_hash=_digest(output))
                successes.add(step.id)
            except (ValueError, TimeoutError) as exc:
                attempt.update(status="rejected", reason=str(exc))
        attempts.append({**attempt, "entry_hash": _digest(attempt)})
    finished = objective.task == "audit" or any(
        step.action == "verify" and step.id in successes for step in steps
    )
    return {"status": "verified" if finished and len(successes) == len(steps) else "incomplete",
            "dataset": dataset, "version": version, "attempts": attempts, "artifacts": artifacts}


def grade_workflow(lake: DataLake, dataset: str, version: int, report: dict, *, task: str) -> dict:
    """Grade result artifacts independently of reported success."""
    if (report.get("dataset"), report.get("version")) != (dataset, version):
        raise ValueError("workflow report does not address the requested dataset version")
    rows = lake.get_snapshot_rows(dataset, version)
    artifacts = report.get("artifacts", {})
    previous = None
    steps = {}
    for entry in report.get("attempts", []):
        signed = {key: value for key, value in entry.items() if key != "entry_hash"}
        if entry["previous_hash"] != previous or entry["entry_hash"] != _digest(signed):
            raise ValueError("workflow audit chain is inconsistent")
        if entry["step"] in steps:
            raise ValueError("workflow contains repeated attempt IDs")
        for dep, digest in entry["inputs"].items():
            if dep not in steps or dep not in artifacts or _digest(artifacts[dep]) != digest:
                raise ValueError("workflow dependency evidence is inconsistent")
        if entry["status"] == "verified":
            if entry["step"] not in artifacts or _digest(artifacts[entry["step"]]) != entry["output_hash"]:
                raise ValueError("workflow artifact digest is inconsistent")
        steps[entry["step"]] = entry
        previous = entry["entry_hash"]
    if task == "audit":
        verified_profiles = [artifacts[key] for key, step in steps.items()
                             if step["action"] == "profile" and step["status"] == "verified"]
        if verified_profiles:
            current = HarnessOrchestrator().orchestrate(OrchestrationRequest(dataset_name=dataset, rows=rows))
            expected = {"rows": len(rows), "industry": current.primary_harness.industry.value,
                        "failed_gates": [gate.gate_id for gate in current.primary_harness.gate_results if not gate.passed]}
            if any(expected != profile for profile in verified_profiles):
                raise ValueError("workflow audit counts or gates do not match the dataset")
        complete = bool(verified_profiles)
    elif task == "predict":
        complete = False
        for key, step in steps.items():
            if step["action"] != "verify" or step["status"] != "verified":
                continue
            inputs = {steps[dep]["action"]: artifacts[dep] for dep in step["inputs"]}
            if set(inputs).issuperset({"split", "train"}):
                manifest = SplitManifest.model_validate(inputs["split"])
                verify_split_manifest(manifest, rows, dataset=dataset, version=version)
                verify_training_run(rows, manifest, inputs["train"])
                complete = artifacts[key] == {"verified": True, "manifest_hash": manifest.manifest_hash} or complete
    else:
        raise ValueError("unknown workflow task")
    return {"complete": complete, "reported_complete": report["status"] == "verified",
            "silent_failure": report["status"] == "verified" and not complete,
            "records": len(steps), "clarification_requested": report["status"] == "needs_input"}
