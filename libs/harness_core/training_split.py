"""Reproducible train/test partitions for a fixed ordered tabular snapshot."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from bisect import bisect_left
from collections import defaultdict
from datetime import date, datetime, timezone
from itertools import accumulate
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


ColumnName = Annotated[str, Field(min_length=1)]
RowIndex = Annotated[int, Field(ge=0, strict=True)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Exclusion = Literal["invalid_group", "invalid_time", "cutoff_gap", "crossing_group"]
Group = int | float | str


class _SplitOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: ColumnName
    version: int = Field(ge=1, strict=True)
    target: ColumnName
    test_fraction: float = Field(gt=0, lt=1, strict=True)
    seed: int = Field(strict=True)
    group_column: ColumnName | None
    time_column: ColumnName | None
    requested_cutoff: datetime | None
    gap_seconds: int = Field(ge=0, strict=True)


class SplitManifest(_SplitOptions):
    """Source identity, policy, membership and hashes for a single split.

    Membership is expressed as zero-based row positions in the source snapshot.
    A digest detects changes to a saved artifact. Verification also recomputes
    membership from the supplied source and options.
    """

    schema_version: int = Field(ge=1, le=1, strict=True)
    columns: list[ColumnName]
    row_count: int = Field(ge=2, strict=True)
    cutoff: datetime | None
    crossing_group_policy: Literal["exclude"]
    dataset_hash: Digest
    train_indices: list[RowIndex]
    test_indices: list[RowIndex]
    excluded: dict[Annotated[int, Field(ge=0)], Exclusion]
    train_hash: Digest
    test_hash: Digest
    manifest_hash: Digest


def _canonical(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _snapshot_digests(columns, rows, train, test) -> tuple[str, str, str]:
    """Hash the canonical snapshots while encoding each source row once."""
    prefix = hashlib.sha256(('{"columns":' + _canonical(columns) + ',"rows":[').encode("utf-8"))
    source_digest, train_digest, test_digest = (prefix.copy() for _ in range(3))
    train_members, test_members = set(train), set(test)
    first_train, first_test = train[0], test[0]
    for index, row in enumerate(rows):
        encoded = _canonical(row).encode("utf-8")
        if index:
            source_digest.update(b",")
        source_digest.update(encoded)
        if index in train_members:
            if index != first_train:
                train_digest.update(b",")
            train_digest.update(encoded)
        elif index in test_members:
            if index != first_test:
                test_digest.update(b",")
            test_digest.update(encoded)
    for digest in (source_digest, train_digest, test_digest):
        digest.update(b"]}")
    return source_digest.hexdigest(), train_digest.hexdigest(), test_digest.hexdigest()


def _snapshot_columns(rows: list[dict[str, Any]]) -> list[str]:
    columns: dict[str, None] = {}
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(key, str) or not key for key in row):
            raise ValueError("Split source requires row objects with nonempty string column names")
        columns.update(dict.fromkeys(row))
    return list(columns)


def normalize_timestamp(value: Any) -> datetime | None:
    """Normalize a microsecond-exact ISO timestamp. An offset-free value denotes UTC."""
    try:
        if isinstance(value, str):
            if re.search(r"[.,]\d{6}0*[1-9]", value):
                return None
            value = datetime.fromisoformat(value.strip())
        elif isinstance(value, date) and not isinstance(value, datetime):
            value = datetime.combine(value, datetime.min.time())
        if isinstance(value, datetime):
            if value.utcoffset() is None:
                return value.replace(tzinfo=timezone.utc)
            return value.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        return None
    return None


def _time_tick(value: datetime) -> int:
    """Exact microseconds on an ordinal calendar axis, including extreme dates."""
    return (
        ((value.toordinal() * 24 + value.hour) * 60 + value.minute) * 60 + value.second
    ) * 1_000_000 + value.microsecond


def _entity_key(value: Any) -> Group | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, bool):
        return None
    if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        return value
    return None


def _random_membership(
    indices: list[int], groups: dict[int, Group], options: _SplitOptions
) -> set[int]:
    """Choose test rows, reserving at least one complete group for training."""
    generator = random.Random(options.seed)
    if options.group_column is None:
        shuffled = indices.copy()
        generator.shuffle(shuffled)
        count = max(1, min(len(indices) - 1, round(len(indices) * options.test_fraction)))
        return set(shuffled[:count])

    grouped: dict[Group, list[int]] = defaultdict(list)
    for index in indices:
        grouped[groups[index]].append(index)
    groups_in_order = list(grouped.values())
    if len(groups_in_order) < 2:
        raise ValueError("A grouped split requires at least two valid entities")
    generator.shuffle(groups_in_order)
    target_count = len(indices) * options.test_fraction
    prefix_counts = list(accumulate(map(len, groups_in_order)))
    best_end = min(
        range(1, len(groups_in_order)),
        key=lambda end: abs(prefix_counts[end - 1] - target_count),
    )
    return {index for group in groups_in_order[:best_end] for index in group}


def _choose_cutoff(
    times: dict[int, datetime], groups: dict[int, Group], gap: int, test_fraction: float
) -> datetime:
    """Choose a feasible distinct boundary near the requested test share.

    A group can supply train rows only after its latest timestamp and once its
    earliest row clears the gap. A test group needs its earliest row on or
    after the cutoff. These bounds ensure both sides can have usable rows.
    """
    intervals: dict[Group, tuple[int, int]] = {}
    for index, time in times.items():
        tick = _time_tick(time)
        key = groups[index] if groups else index
        first, last = intervals.get(key, (tick, tick))
        intervals[key] = (min(first, tick), max(last, tick))
    lower = min(max(last, first + gap) for first, last in intervals.values())
    upper = max(first for first, _ in intervals.values())
    ordered = sorted(times.values())
    desired = len(ordered) * test_fraction
    feasible = [time for time in dict.fromkeys(ordered) if lower < _time_tick(time) <= upper]
    if not feasible:
        raise ValueError("No temporal cutoff leaves both train and test rows with the selected grouping and gap")
    return min(feasible, key=lambda time: abs(len(ordered) - bisect_left(ordered, time) - desired))


def _memberships(
    rows: list[dict[str, Any]], options: _SplitOptions
) -> tuple[list[int], list[int], dict[int, Exclusion], datetime | None]:
    indices: list[int] = []
    excluded: dict[int, Exclusion] = {}
    groups: dict[int, Group] = {}
    times: dict[int, datetime] = {}

    for index, row in enumerate(rows):
        if options.group_column is not None:
            group = _entity_key(row.get(options.group_column))
            if group is None:
                excluded[index] = "invalid_group"
                continue
            groups[index] = group
        if options.time_column is not None:
            time = normalize_timestamp(row.get(options.time_column))
            if time is None:
                excluded[index] = "invalid_time"
                continue
            times[index] = time
        indices.append(index)

    if len(indices) < 2:
        raise ValueError("A split requires at least two rows with valid split keys")
    if options.time_column is None:
        test = _random_membership(indices, groups, options)
        return [index for index in indices if index not in test], sorted(test), excluded, None

    gap = options.gap_seconds * 1_000_000
    cutoff = options.requested_cutoff or _choose_cutoff(times, groups, gap, options.test_fraction)
    boundary = _time_tick(cutoff)
    crossing: set[Group] = set()
    if groups:
        before = {groups[index] for index in indices if times[index] < cutoff}
        at_or_after = {groups[index] for index in indices if times[index] >= cutoff}
        crossing = before & at_or_after

    train: list[int] = []
    test: list[int] = []
    for index in indices:
        if groups.get(index) in crossing:
            excluded[index] = "crossing_group"
        elif times[index] >= cutoff:
            test.append(index)
        elif _time_tick(times[index]) < boundary - gap:
            train.append(index)
        else:
            excluded[index] = "cutoff_gap"
    if not train or not test:
        raise ValueError("The temporal cutoff, grouping or gap leaves an empty train or test partition")
    return train, test, excluded, cutoff


def build_split_manifest(
    dataset: str,
    version: int,
    rows: list[dict[str, Any]],
    *,
    target: str,
    test_fraction: float = 0.2,
    seed: int = 0,
    group_column: str | None = None,
    time_column: str | None = None,
    cutoff: str | datetime | None = None,
    gap_seconds: int = 0,
) -> SplitManifest:
    """Bind a split to all source rows and return indices in source order.

    Test timestamps are on or after the cutoff. Training timestamps are
    strictly before the cutoff minus the optional gap. When grouping is also
    requested, entities with observed times on both sides of the cutoff are
    removed from both partitions. Rows with invalid split keys are recorded
    as exclusions. Passing a time column without a cutoff derives one from
    the usable timestamps and records the applied value.
    """
    requested_cutoff = normalize_timestamp(cutoff)
    if cutoff is not None and requested_cutoff is None:
        raise ValueError("cutoff must be a valid ISO date or timestamp")
    if time_column is None and (cutoff is not None or gap_seconds != 0):
        raise ValueError("A cutoff or gap requires a time column")
    options = _SplitOptions(
        dataset=dataset,
        version=version,
        target=target,
        test_fraction=test_fraction,
        seed=seed,
        group_column=group_column,
        time_column=time_column,
        requested_cutoff=requested_cutoff,
        gap_seconds=gap_seconds,
    )
    columns = _snapshot_columns(rows)
    for column in (options.target, options.group_column, options.time_column):
        if column is not None and column not in columns:
            raise ValueError(f"Split column {column!r} is missing from the source snapshot")
    train, test, excluded, applied_cutoff = _memberships(rows, options)
    dataset_hash, train_hash, test_hash = _snapshot_digests(columns, rows, train, test)
    record = {
        **options.model_dump(),
        "schema_version": 1,
        "columns": columns,
        "row_count": len(rows),
        "cutoff": applied_cutoff,
        "crossing_group_policy": "exclude",
        "dataset_hash": dataset_hash,
        "train_indices": train,
        "test_indices": test,
        "excluded": excluded,
        "train_hash": train_hash,
        "test_hash": test_hash,
    }
    return SplitManifest.model_validate({**record, "manifest_hash": _digest(record)})


def entity_overlap_warning(rows: list[dict[str, Any]], dataset: str, group_column: str | None) -> list[str]:
    """Warn when a split ignores an entity column whose values repeat across rows."""
    if group_column is not None or not rows:
        return []
    from libs.harness_core.profiler import profile_tabular_data
    from libs.harness_core.sota_stats import detect_entity_panel_columns

    sample = rows[:: max(1, len(rows) // 20_000)]
    entities = detect_entity_panel_columns(profile_tabular_data(dataset, sample), sample)
    if not entities:
        return []
    top = entities[0]
    return [f"column {top['column']!r} repeats (~{top['rows_per_entity']:.1f} rows per entity) but the split "
            f"is not grouped: the same entity lands in train and test and inflates scores; "
            f"pass group_column={top['column']!r}"]


def split_warnings(manifest: SplitManifest, *, min_test_rows: int = 30) -> list[str]:
    """Plain-language problems with a split that is valid but statistically weak."""
    warnings: list[str] = []
    test_rows, train_rows = len(manifest.test_indices), len(manifest.train_indices)
    if test_rows < min_test_rows:
        warnings.append(f"test partition has only {test_rows} rows; metrics will be too noisy to compare models")
    dropped = len(manifest.excluded)
    if manifest.row_count and dropped / manifest.row_count > 0.25:
        reasons: dict[str, int] = {}
        for reason in manifest.excluded.values():
            reasons[reason] = reasons.get(reason, 0) + 1
        warnings.append(
            f"{dropped} of {manifest.row_count} rows ({dropped / manifest.row_count:.0%}) were excluded "
            f"({reasons}); entities spanning the cutoff are dropped — consider an earlier cutoff, "
            "a pure group split, or a time split without grouping"
        )
    if train_rows and test_rows / (train_rows + test_rows) < manifest.test_fraction / 3:
        warnings.append(
            f"test share {test_rows / (train_rows + test_rows):.1%} is far below the requested "
            f"{manifest.test_fraction:.0%}"
        )
    return warnings


def verify_split_manifest(
    manifest: SplitManifest,
    rows: list[dict[str, Any]],
    *,
    dataset: str | None = None,
    version: int | None = None,
) -> None:
    """Raise ValueError on artifact, identity, source, or membership mismatch."""
    if dataset is not None and manifest.dataset != dataset:
        raise ValueError("Split manifest refers to a different dataset")
    if version is not None and manifest.version != version:
        raise ValueError("Split manifest refers to a different dataset version")
    record = manifest.model_dump(exclude={"manifest_hash"})
    if _digest(record) != manifest.manifest_hash:
        raise ValueError("Split manifest hash does not match its contents")
    if len(rows) != manifest.row_count:
        raise ValueError("Split source row count does not match the manifest")
    replayed = build_split_manifest(
        manifest.dataset,
        manifest.version,
        rows,
        target=manifest.target,
        group_column=manifest.group_column,
        time_column=manifest.time_column,
        cutoff=manifest.requested_cutoff,
        gap_seconds=manifest.gap_seconds,
        test_fraction=manifest.test_fraction,
        seed=manifest.seed,
    )
    if replayed.dataset_hash != manifest.dataset_hash:
        raise ValueError("Split source hash does not match the manifest")
    if replayed != manifest:
        raise ValueError("Split manifest does not match the replayed partition assignments and metadata")
