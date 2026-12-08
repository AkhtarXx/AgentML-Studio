"""Explicit, replayable projection of nested JSON into tabular rows."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr

from studio.datalake import DataLake
from studio.lineage import canonical_json, content_hash


Segment = StrictStr | Annotated[int, Field(ge=0, strict=True)]
ABSENT = object()


class ProjectionField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    path: list[Segment] = Field(min_length=1, max_length=32)
    kind: Literal["any", "string", "number", "integer", "boolean"] = "any"
    required: bool = False


class ProjectionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[Segment] = Field(default_factory=list, max_length=32)
    fields: list[ProjectionField] = Field(min_length=1, max_length=512)
    max_records: int = Field(default=100000, ge=1, le=1000000, strict=True)


def _walk(value, path):
    for segment in path:
        if isinstance(segment, str) and isinstance(value, dict):
            value = value.get(segment, ABSENT)
        elif isinstance(segment, int) and isinstance(value, list):
            value = value[segment] if segment < len(value) else ABSENT
        else:
            raise ValueError("projection path encountered the wrong container type")
        if value is ABSENT:
            return ABSENT
    return value


def _unique_object(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise ValueError("source JSON contains a duplicate object key")
        output[key] = value
    return output


def _invalid_constant(_value):
    raise ValueError("source JSON contains a non-finite literal")


def _read_scalar(value, field, index):
    if value is ABSENT or value is None:
        if field.required:
            raise ValueError(f"record {index} is missing a value for required field {field.name!r}")
        return None
    if not isinstance(value, (bool, int, float, str)) or isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"record {index} field {field.name!r} requires a finite scalar")
    matches_kind = {
        "any": True, "string": type(value) is str, "integer": type(value) is int,
        "number": type(value) in (int, float), "boolean": type(value) is bool,
    }
    if not matches_kind[field.kind]:
        raise ValueError(f"record {index} field {field.name!r} requires {field.kind}")
    return value


def project_json(path: Path, plan: ProjectionPlan) -> dict:
    """Read a bounded UTF-8 JSON file and apply an explicit one-record-per-row mapping."""
    max_bytes = 64 * 1024 * 1024
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("projection source exceeds the 64 MiB local JSON limit")
    names = [field.name for field in plan.fields]
    if len(set(names)) != len(names) or any(
        name.startswith("\ufeff") or DataLake._needs_formula_quote(name) for name in names
    ):
        raise ValueError("projection field names must be distinct and round-trip as lake columns")
    document = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    records = _walk(document, plan.records)
    if not isinstance(records, list) or not records or len(records) > plan.max_records:
        raise ValueError("projection requires a nonempty record array within max_records")
    rows = []
    null_counts = dict.fromkeys(names, 0)
    for index, original in enumerate(records):
        row = {}
        for field in plan.fields:
            try:
                cell = _walk(original, field.path)
            except ValueError as exc:
                raise ValueError(f"record {index} field {field.name!r}: {exc}") from exc
            value = _read_scalar(cell, field, index)
            null_counts[field.name] += value is None
            row[field.name] = value
        rows.append(row)
    return {
        "schema_version": 1, "plan": plan.model_dump(mode="json"),
        "source_hash": hashlib.sha256(raw).hexdigest(),
        "row_count": len(rows), "null_counts": null_counts, "output_hash": content_hash(rows, names),
        "rows": rows,
    }


def verify_projection(path: Path, artifact: dict) -> list[dict]:
    """Recreate a JSON projection and return verified rows for the lake."""
    plan = ProjectionPlan.model_validate(artifact["plan"])
    expected = project_json(path, plan)
    if canonical_json(expected) != canonical_json(artifact):
        raise ValueError("projection artifact differs from the replayed plan or source bytes")
    return expected["rows"]
