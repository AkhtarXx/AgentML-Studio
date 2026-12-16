"""Train-only augmentation experiments using conditional tabular resampling."""

from __future__ import annotations

import math
import random
import time
from collections import Counter, defaultdict

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.profiler import parse_dirty_numeric
from libs.harness_core.training_split import SplitManifest, verify_split_manifest
from studio.lineage import canonical_json, content_hash
from studio.trainer import (
    TrainingConfig, _domain_exclusions, _fit, _fit_encoder, _matrix, _predict,
    _target, _validate_features, resolve_default_budget, scores,
)


class GenerationPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allowed_values: dict[str, list[str]] = Field(default_factory=dict)
    bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    preserve_pairs: list[tuple[str, str]] = Field(default_factory=list)


class ScarcityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: str = Field(pattern=r"^(small_dataset|few_labels|rare_class)$")
    fraction: float = Field(default=.5, gt=0, le=1)
    generated_rows: int = Field(default=100, ge=1, le=10000)
    seed: int = 0
    generation_policy: GenerationPolicy = Field(default_factory=GenerationPolicy)


def _synthetic_rows(train, columns, target, count, rng, policy):
    by_label = defaultdict(list)
    numeric = {}
    for column in columns:
        values = [row.get(column) for row in train if row.get(column) is not None]
        parsed = [value for item in values if (value := parse_dirty_numeric(item)) is not None]
        if parsed and len(parsed) == len(values):
            lo, hi = min(parsed), max(parsed)
            numeric[column] = (lo, hi)
    for row in train:
        by_label[str(row[target])].append(row)
    def key(row):
        return canonical_json([
            parse_dirty_numeric(row.get(column)) if column in numeric else row.get(column)
            for column in [*columns, target]
        ])

    known = {key(row) for row in train}
    rejected_matches = set()
    pairs = {
        (left, right): {(str(row.get(left)), str(row.get(right))) for row in train}
        for left, right in policy.preserve_pairs
    }

    def valid(row):
        for column, allowed in policy.allowed_values.items():
            if row.get(column) is not None and str(row[column]) not in allowed:
                return False
        for column, (lower, upper) in policy.bounds.items():
            if row.get(column) is not None:
                parsed = parse_dirty_numeric(row[column])
                if parsed is None or not lower <= parsed <= upper:
                    return False
        return all((str(row.get(left)), str(row.get(right))) in allowed for (left, right), allowed in pairs.items())

    examples = []
    rejected = Counter()
    labels = sorted(by_label)
    for _ in range(count * 10):
        label = labels[len(examples) % len(labels)]
        first, second = rng.choices(by_label[label], k=2)
        alpha = rng.uniform(.15, .85)
        row = {target: first[target]}
        for column in columns:
            a, b = first.get(column), second.get(column)
            if column in numeric and a is not None and b is not None:
                lower, upper = numeric[column]
                scale = max(abs(lower), abs(upper), 1.)
                combined = ((1 - alpha) * (parse_dirty_numeric(a)/scale) + alpha * (parse_dirty_numeric(b)/scale))
                value = max(lower, min(upper, combined * scale))
                row[column] = value
            else:
                row[column] = a
        if not valid(row):
            rejected["constraint"] += 1
            continue
        # Compare logical values, including numeric values serialized through a CSV snapshot.
        semantic_key = key(row)
        if semantic_key in known:
            rejected["exact_training_match"] += 1
            continue
        if semantic_key in rejected_matches:
            rejected["duplicate_logical_row"] += 1
            continue
        rejected_matches.add(semantic_key)
        examples.append(row)
        if len(examples) == count:
            break
    return examples, dict(rejected)


def _fidelity(real, synthetic, columns, target):
    report = {}
    for column in [*columns, target]:
        before = [row.get(column) for row in real]
        after = [row.get(column) for row in synthetic]
        numeric = [parse_dirty_numeric(value) for value in before + after if value is not None]
        entry = {"real_missing_rate": before.count(None)/len(before),
                 "synthetic_missing_rate": after.count(None)/len(after)}
        if column != target and numeric and None not in numeric:
            points = [np.array([parse_dirty_numeric(value) for value in values if value is not None]) for values in (before, after)]
            if all(len(values) for values in points):
                entry["real_quantiles"] = np.quantile(points[0], [.1, .5, .9]).tolist()
                entry["synthetic_quantiles"] = np.quantile(points[1], [.1, .5, .9]).tolist()
        else:
            counts = [Counter(str(value) for value in values if value is not None) for values in (before, after)]
            entry["category_coverage"] = len(counts[0].keys() & counts[1].keys()) / max(1, len(counts[0]))
            rare = {key for key, size in counts[0].items() if size <= 2}
            entry["rare_levels_covered"] = len(rare & counts[1].keys())
            entry["rare_levels_total"] = len(rare)
        report[column] = entry
    return report


def _scenario(fitted_pool, manifest, training, config):
    if training.task != "classification" or training.derived:
        raise ValueError("scarcity experiments support binary classification with explicit source features")
    rng = random.Random(config.seed)
    if not set(config.generation_policy.allowed_values).union(config.generation_policy.bounds).issubset(training.features):
        raise ValueError("generation constraints must refer to selected features")
    if any(lower > upper or not math.isfinite(lower) or not math.isfinite(upper)
           for lower, upper in config.generation_policy.bounds.values()):
        raise ValueError("generation bounds must be finite and ordered")
    if any(not set(pair).issubset(training.features) for pair in config.generation_policy.preserve_pairs):
        raise ValueError("relationship constraints must refer to selected features")
    _, labels = _target(fitted_pool, manifest.target, training.task)
    grouped_indices = {label: [i for i, row in enumerate(fitted_pool) if str(row[manifest.target]) == label] for label in labels}
    minority = min(labels, key=lambda label: len(grouped_indices[label]))
    kept = set()
    for label, indices in grouped_indices.items():
        fraction = 1. if config.scenario == "rare_class" and label != minority else config.fraction
        kept.update(rng.sample(indices, max(1, round(len(indices) * fraction))))
    selected = [row for index, row in enumerate(fitted_pool) if index in kept]
    generated, rejections = _synthetic_rows(
        selected, training.features, manifest.target, config.generated_rows, rng, config.generation_policy,
    ) if config.scenario != "few_labels" else ([], {})
    return rng, labels, minority, kept, selected, generated, rejections


def _artifact(manifest, training, config, generated):
    return {"count": len(generated), "source": manifest.train_hash, "seed": config.seed,
            "hash": content_hash(generated, [*training.features, manifest.target]),
            "rows": [{"synthetic": True, "data": row} for row in generated]}


def verify_synthetic_artifact(rows, manifest: SplitManifest, training: TrainingConfig,
                              config: ScarcityConfig, artifact: dict):
    """Check generated data and provenance without fitting a predictive model."""
    verify_split_manifest(manifest, rows)
    fitted_pool = [rows[index] for index in manifest.train_indices]
    _, prohibited = _domain_exclusions(fitted_pool, training, manifest)
    _validate_features(manifest, training, prohibited)
    _, _, _, _, _, generated, _ = _scenario(fitted_pool, manifest, training, config)
    if _artifact(manifest, training, config, generated) != artifact:
        raise ValueError("synthetic artifact disagrees with the verified training partition and generation policy")


def run_scarcity_experiment(rows, manifest: SplitManifest, training: TrainingConfig, config: ScarcityConfig):
    """Compare augmentation arms on the same untouched holdout."""
    verify_split_manifest(manifest, rows)
    # Wave 12 (B2): an unset budget_seconds resolves to the trainer's
    # row-scaled ladder here too — the deadline arithmetic below reads it
    # directly and a None would crash it (the same default train_baseline
    # itself resolves).
    training = resolve_default_budget(training, len(rows))
    started = time.monotonic()
    fitted_pool = [rows[index] for index in manifest.train_indices]
    test = [rows[index] for index in manifest.test_indices]
    _, prohibited = _domain_exclusions(fitted_pool, training, manifest)
    _validate_features(manifest, training, prohibited)
    rng, labels, minority, kept, selected, generated, rejections = _scenario(fitted_pool, manifest, training, config)
    encoder = _fit_encoder(selected, training.features, training.sentinels)
    y_test, _ = _target(test, manifest.target, training.task, labels)
    holdout = _matrix(test, encoder, training.sentinels)
    label_counts = Counter(str(row[manifest.target]) for row in selected)
    minority_rows = [row for row in selected if str(row[manifest.target]) == minority]
    extra = [rng.choice(minority_rows) for _ in range(config.generated_rows)]
    arms = {"real_only": selected, "resampled": selected + extra}
    if generated and {str(row[manifest.target]) for row in generated} == set(labels):
        arms.update({"synthetic_only": generated, "real_plus_synthetic": selected + generated})
    elif config.scenario == "few_labels":
        unlabeled_rows = [
            {column: row.get(column) for column in training.features}
            for index, row in enumerate(fitted_pool) if index not in kept
        ]
        if unlabeled_rows:
            y_real, _ = _target(selected, manifest.target, training.task, labels)
            model = _fit(_matrix(selected, encoder, training.sentinels), y_real, "logistic", time.monotonic() + training.budget_seconds)
            probabilities = _predict(_matrix(unlabeled_rows, encoder, training.sentinels), model)
            pseudo = [
                {**row, manifest.target: labels[int(probability >= .5)]}
                for row, probability in zip(unlabeled_rows, probabilities)
                if probability < .1 or probability > .9
            ]
            if pseudo:
                arms["self_training"] = selected + pseudo
    comparisons = {}
    for name, examples in arms.items():
        start = time.monotonic()
        y_train, _ = _target(examples, manifest.target, training.task, labels)
        try:
            model = _fit(_matrix(examples, encoder, training.sentinels), y_train, "logistic", start + training.budget_seconds)
        except TimeoutError:
            comparisons[name] = {"status": "timed_out", "training_rows": len(examples)}
            continue
        estimate = _predict(holdout, model)
        comparisons[name] = {"status": "completed", "training_rows": len(examples),
                             "scores": scores(y_test, estimate, training.task), "seconds": time.monotonic()-start}
    return {
        "manifest_hash": manifest.manifest_hash, "train_hash": manifest.train_hash, "test_hash": manifest.test_hash,
        "scenario": config.scenario, "holdout_rows": len(test), "label_counts": dict(label_counts),
        "training_rows_available": len(fitted_pool), "config": config.model_dump(mode="json"),
        "comparisons": comparisons, "generation_status": (
            "not_applicable" if config.scenario == "few_labels" else "complete"
            if len(generated) == config.generated_rows else "insufficient_distinct_rows"
        ),
        "generation_rejections": rejections, "fidelity": _fidelity(selected, generated, training.features, manifest.target) if generated else {},
        "synthetic": _artifact(manifest, training, config, generated),
        "seconds": time.monotonic()-started,
    }
