"""Point-in-time joins over ordered, versioned data lake snapshots."""

from __future__ import annotations

from collections import Counter
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.training_split import normalize_timestamp
from studio.datalake import DataLake
from studio.lineage import canonical_json, content_hash


Name = Annotated[str, Field(min_length=1)]


class Snapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: Name
    version: int = Field(ge=1, strict=True)


class FeatureSource(Snapshot):
    keys: list[Name] = Field(min_length=1)
    event_time: Name
    available_time: Name
    fields: dict[Name, Name] = Field(min_length=1)
    max_age_seconds: int | None = Field(default=None, ge=1, strict=True)


class RelationalPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    anchor: Snapshot
    keys: list[Name] = Field(min_length=1)
    prediction_time: Name
    sources: list[FeatureSource] = Field(min_length=1)


def read_snapshot(lake: DataLake, snapshot: Snapshot):
    rows = lake.get_snapshot_rows(snapshot.dataset, snapshot.version)
    if not rows:
        raise ValueError(f"dataset {snapshot.dataset!r} v{snapshot.version} is empty")
    return rows


def _require_columns(rows, names, label):
    if missing := set(names).difference(rows[0]):
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")


def _keys(row, columns):
    values = tuple(row.get(column) for column in columns)
    return values if all(isinstance(value, str) and value.strip() for value in values) else None


def _too_old(prediction, event, max_seconds):
    if max_seconds is None:
        return False
    age = prediction - event
    return (age.days * 86400 + age.seconds, age.microseconds) > (max_seconds, 0)


def _join_source(anchor_timeline, outputs, feature_rows, source):
    _require_columns(feature_rows, [*source.keys, source.event_time, source.available_time, *source.fields], source.dataset)
    events = []
    seen = set()
    for index, row in enumerate(feature_rows):
        key = _keys(row, source.keys)
        event = normalize_timestamp(row.get(source.event_time))
        available = normalize_timestamp(row.get(source.available_time))
        if key is None or event is None or available is None:
            raise ValueError(f"{source.dataset!r} source row {index} has an invalid key or timestamp")
        identity = key, event, available
        if identity in seen:
            raise ValueError(f"{source.dataset!r} has an ambiguous duplicate feature revision at row {index}")
        seen.add(identity)
        activation = max((event, True), (available, False))
        events.append((activation, key, (event, available, index)))
    events.sort(key=lambda item: item[0])
    current = {}
    position = 0
    matches = [None] * len(outputs)
    reasons = Counter()
    fields = sorted(source.fields.items(), key=lambda pair: pair[1])
    for prediction, anchor_index, key in anchor_timeline:
        while position < len(events) and events[position][0] <= (prediction, False):
            _, entity, revision = events[position]
            if entity not in current or revision > current[entity]:
                current[entity] = revision
            position += 1
        revision = current.get(key)
        chosen = None
        if key is None:
            reasons["missing_anchor_key"] += 1
        elif revision is None:
            reasons["no_eligible_feature"] += 1
        elif _too_old(prediction, revision[0], source.max_age_seconds):
            reasons["stale_feature"] += 1
        else:
            chosen = revision[2]
            matches[anchor_index] = chosen

        feature = feature_rows[chosen] if chosen is not None else {}
        outputs[anchor_index].update({name: feature.get(column) for column, name in fields})
    return {
        "snapshot": Snapshot(dataset=source.dataset, version=source.version).model_dump(),
        "source_hash": content_hash(feature_rows, list(feature_rows[0])),
        "feature_rows": len(feature_rows),
        "matched_rows": len(outputs) - reasons.total(),
        "unmatched": dict(reasons),
        "match_indices": matches,
    }


def build_relational_features(lake: DataLake, plan: RelationalPlan) -> dict:
    """Join strictly past events whose revisions were available by prediction time."""
    anchors = read_snapshot(lake, plan.anchor)
    _require_columns(anchors, [*plan.keys, plan.prediction_time], "anchor")
    if len(set(plan.keys)) != len(plan.keys) or plan.prediction_time in plan.keys:
        raise ValueError("anchor entity keys must be distinct from each other and the prediction time")
    output_columns = set(anchors[0])
    for source in plan.sources:
        if len(source.keys) != len(plan.keys) or len(set(source.keys)) != len(source.keys):
            raise ValueError("feature keys must align positionally with the anchor keys")
        clocks = {source.event_time, source.available_time}
        if len(clocks) != 2 or clocks.intersection(source.keys):
            raise ValueError("feature event time and availability require distinct non-key columns")
        if set(source.fields).intersection(clocks | set(source.keys)):
            raise ValueError("feature mapping must exclude source clocks and keys")
        names = set(source.fields.values())
        if (len(names) != len(source.fields) or names.intersection(output_columns)
                or any(name.startswith("\ufeff") or DataLake._needs_formula_quote(name) for name in names)):
            raise ValueError("feature output names collide or cannot round-trip as lake columns")
        output_columns.update(names)
    timeline = []
    for index, row in enumerate(anchors):
        prediction = normalize_timestamp(row.get(plan.prediction_time))
        if prediction is None:
            raise ValueError(f"anchor row {index} has an invalid prediction time")
        timeline.append((prediction, index, _keys(row, plan.keys)))
    timeline.sort()
    outputs = [dict(row) for row in anchors]
    traces = [
        _join_source(timeline, outputs, read_snapshot(lake, source), source)
        for source in plan.sources
    ]
    return {
        "schema_version": 1, "plan": plan.model_dump(mode="json"),
        "anchor_hash": content_hash(anchors, list(anchors[0])),
        "sources": traces, "row_count": len(outputs),
        "output_hash": content_hash(outputs, list(outputs[0])), "rows": outputs,
    }


def verify_relational_features(lake: DataLake, artifact: dict) -> list[dict]:
    """Rebuild the saved plan and reject changes to any recorded evidence."""
    plan = RelationalPlan.model_validate(artifact["plan"])
    expected = build_relational_features(lake, plan)
    if canonical_json(expected) != canonical_json(artifact):
        raise ValueError("relational artifact differs from the replayed plan or source snapshots")
    return expected["rows"]
