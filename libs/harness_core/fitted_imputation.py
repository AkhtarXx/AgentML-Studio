"""Fit simple imputation statistics from a verified training partition."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from statistics import mean, mode
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, StrictInt, StrictStr

from libs.harness_core.profiler import parse_dirty_numeric
from libs.harness_core.training_split import SplitManifest, verify_split_manifest


Statistic = Literal["mean", "median", "mode"]
FillValue = StrictBool | StrictInt | StrictFloat | StrictStr


class FittedImputation(BaseModel):
    """Serializable imputation state tied to ordered training rows and columns."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    schema_version: Literal[1] = 1
    training_hash: str
    statistic: Statistic
    columns: list[str]
    fill_values: dict[str, FillValue]
    unresolved_columns: list[str]


def _column_fill(values: list[Any], statistic: Statistic) -> FillValue | None:
    if statistic == "mode":
        if any(not isinstance(value, (bool, int, float, str)) for value in values):
            raise ValueError("mode imputation requires scalar values in the training partition")
        values = [value for value in values if not isinstance(value, float) or math.isfinite(value)]
        return mode(values) if values else None

    numbers = [number for value in values if (number := parse_dirty_numeric(value)) is not None]
    if not numbers:
        return None
    if statistic == "mean":
        return mean(numbers)
    numbers.sort()
    middle, remainder = divmod(len(numbers), 2)
    if remainder:
        return numbers[middle]
    return mean(numbers[middle - 1:middle + 1])


def _fit_verified_partition(
    rows: list[dict[str, Any]],
    manifest: SplitManifest,
    columns: Sequence[str],
    statistic: Statistic,
) -> FittedImputation:
    if statistic not in ("mean", "median", "mode"):
        raise ValueError("imputation statistic must be mean, median, or mode")
    if isinstance(columns, str) or not columns or any(not isinstance(column, str) for column in columns):
        raise ValueError("imputation requires a non-empty list of column names")
    if len(columns) != len(set(columns)):
        raise ValueError("imputation columns must be unique")
    missing = set(columns).difference(manifest.columns)
    if missing:
        raise ValueError(f"imputation columns are absent from the split: {sorted(missing)}")
    protected = set(columns).intersection((manifest.target, manifest.group_column, manifest.time_column))
    if protected:
        raise ValueError(f"cannot impute the target or split key columns: {sorted(protected)}")

    training_rows = [rows[index] for index in manifest.train_indices]
    fill_values: dict[str, FillValue] = {}
    for column in columns:
        observed = [row[column] for row in training_rows if row.get(column) is not None]
        fill = _column_fill(observed, statistic)
        if fill is not None:
            fill_values[column] = fill
    return FittedImputation(
        training_hash=manifest.train_hash,
        statistic=statistic,
        columns=list(columns),
        fill_values=fill_values,
        unresolved_columns=[column for column in columns if column not in fill_values],
    )


def fit_imputation(
    rows: list[dict[str, Any]],
    manifest: SplitManifest,
    *,
    columns: Sequence[str],
    statistic: Statistic,
) -> FittedImputation:
    """Validate the split and learn fill values using its training rows."""
    verify_split_manifest(manifest, rows)
    return _fit_verified_partition(rows, manifest, columns, statistic)


def verify_fitted_imputation(
    rows: list[dict[str, Any]], manifest: SplitManifest, state: FittedImputation,
) -> None:
    """Raise when the supplied state differs from a deterministic training-only fit."""
    expected = fit_imputation(rows, manifest, columns=state.columns, statistic=state.statistic)
    if json.dumps(state.model_dump(), sort_keys=True) != json.dumps(expected.model_dump(), sort_keys=True):
        raise ValueError("fitted imputation state does not match the training partition")


def apply_fitted_imputation(
    rows: list[dict[str, Any]],
    manifest: SplitManifest,
    state: FittedImputation,
    *,
    partition: Literal["train", "test"],
) -> list[dict[str, Any]]:
    """Return transformed partition rows with observed values intact."""
    if partition not in ("train", "test"):
        raise ValueError("imputation partition must be train or test")
    verify_fitted_imputation(rows, manifest, state)
    indices = manifest.train_indices if partition == "train" else manifest.test_indices
    transformed = []
    for index in indices:
        row = dict(rows[index])
        row.update({column: fill for column, fill in state.fill_values.items() if row.get(column) is None})
        transformed.append(row)
    return transformed
