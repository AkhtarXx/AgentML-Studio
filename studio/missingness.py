"""Missingness assessment and paired reconstruction baselines."""

from __future__ import annotations

import random
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import groupby
from statistics import mean, median, mode

from libs.harness_core.profiler import parse_dirty_numeric


def cell_status(value, *, numeric: bool, sentinels: tuple = ()) -> str:
    if value is None or str(value).strip() == "":
        return "missing"
    if any(str(value).strip().casefold() == str(marker).strip().casefold() for marker in sentinels):
        return "sentinel"
    if numeric and parse_dirty_numeric(value) is None:
        return "invalid"
    return "observed"


def missingness_profile(rows, column, *, numeric, sentinels=(), group_column=None):
    mask = []
    by_group = defaultdict(Counter)
    for row in rows:
        status = cell_status(row.get(column), numeric=numeric, sentinels=sentinels)
        mask.append(status)
        if group_column:
            by_group[str(row.get(group_column))][status] += 1
    groups = [dict(counts) for counts in by_group.values() if counts.total() >= 5]
    return {"column": column, "counts": dict(Counter(mask)), "mask": mask, "group_counts": groups,
            "suppressed_groups": len(by_group) - len(groups)}


def _timestamp(value) -> float:
    try:
        point = datetime.fromisoformat(str(value).strip())
        if point.tzinfo is None:
            point = point.replace(tzinfo=timezone.utc)
        return point.timestamp()
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError("temporal imputation requires valid ISO timestamps") from exc


def temporal_fill(rows, values, *, time_column, group_column=None, method="past"):
    """Fill by strictly earlier observations or offline linear interpolation."""
    if method not in {"past", "linear"}:
        raise ValueError("temporal method must be past or linear")
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        group = row.get(group_column) if group_column else ""
        if group is not None:
            groups[group].append((_timestamp(row.get(time_column)), index))
    output = list(values)
    for positions in groups.values():
        positions.sort()
        by_time = [(point, [index for _, index in group])
                   for point, group in groupby(positions, key=lambda pair: pair[0])]
        last = None
        prior = {}
        for point, indices in by_time:
            for index in indices:
                if last is not None:
                    prior[index] = last
            observed = next((values[index] for index in indices if values[index] is not None), None)
            if observed is not None:
                last = point, observed
        later = None
        for point, indices in reversed(by_time):
            for index in indices:
                if values[index] is not None or index not in prior:
                    continue
                start, value = prior[index]
                if method == "past":
                    output[index] = value
                elif later is not None:
                    end, next_value = later
                    fraction = (point - start) / (end - start)
                    output[index] = (1 - fraction) * value + fraction * next_value
            observed = next((values[index] for index in indices if values[index] is not None), None)
            if observed is not None:
                later = point, observed
    return output


def reconstruct_with_neighbors(rows, values, *, time_column, group_column, neighbors):
    """Use same-time observations from a supplied spatial graph for offline repair."""
    if not group_column or not time_column or not isinstance(neighbors, dict):
        raise ValueError("spatial reconstruction requires entity, time, and a neighbor graph")
    for group, edges in neighbors.items():
        if (not isinstance(edges, dict) or group in edges or any(
            isinstance(weight, bool) or not isinstance(weight, (float, int))
            or not math.isfinite(weight) or weight <= 0 for weight in edges.values()
        )):
            raise ValueError("neighbor edges must have finite positive weights and no self loops")
    observed = defaultdict(list)
    keys = [(str(row.get(group_column) or ""), _timestamp(row.get(time_column))) for row in rows]
    for key, value in zip(keys, values):
        if key[0] and value is not None:
            observed[key].append(value)
    repaired = list(values)
    for index, (group, point) in enumerate(keys):
        if values[index] is not None or not group:
            continue
        available = [(mean(observed[(neighbor, point)]), weight)
                     for neighbor, weight in neighbors.get(group, {}).items() if (neighbor, point) in observed]
        if available:
            scale = max(weight for _, weight in available)
            total = sum(weight/scale for _, weight in available)
            repaired[index] = sum(value * ((weight/scale)/total) for value, weight in available)
    return repaired


def evaluate_imputation(
    training_rows, test_rows, *, column, numeric, fraction=.2, seed=0, strategy="random",
    covariate=None, time_column=None, group_column=None, sentinels=(), neighbors=None,
):
    """Fit on training rows and compare masked-cell recovery on held-out data."""
    if not 0 < fraction < 1:
        raise ValueError("mask fraction must be between zero and one")
    convert = parse_dirty_numeric if numeric else str

    def values(rows):
        return [
            convert(row.get(column)) if cell_status(row.get(column), numeric=numeric, sentinels=sentinels) == "observed"
            else None for row in rows
        ]

    train, observed = values(training_rows), values(test_rows)
    candidates = [index for index, value in enumerate(observed) if value is not None]
    if not candidates:
        raise ValueError("the test partition has no observed cells to mask")
    size = max(1, round(fraction * len(candidates)))
    rng = random.Random(seed)
    if strategy == "random":
        selected = rng.sample(candidates, size)
    elif strategy == "covariate":
        if not covariate or covariate == column:
            raise ValueError("covariate masking requires a different numeric covariate")
        ranked = [(parse_dirty_numeric(test_rows[index].get(covariate)), index) for index in candidates]
        usable = [(value, index) for value, index in ranked if value is not None]
        if len(usable) < size:
            raise ValueError("too few observed covariate values for the requested mask")
        selected = [index for _, index in sorted(usable, reverse=True)[:size]]
    elif strategy == "gap":
        if not time_column:
            raise ValueError("gap masking requires a time column")
        groups = defaultdict(list)
        for index in candidates:
            group = test_rows[index].get(group_column) if group_column else ""
            if group is not None:
                groups[group].append(index)
        eligible = [group for group in groups.values() if len(group) >= size]
        if not eligible:
            raise ValueError("no test entity has enough observed points for the requested gap")
        order = sorted(rng.choice(eligible), key=lambda index: _timestamp(test_rows[index][time_column]))
        start = rng.randrange(len(order) - size + 1)
        selected = order[start:start + size]
    else:
        raise ValueError("unknown masking strategy")
    masked = list(observed)
    for index in selected:
        masked[index] = None
    available = [value for value in train if value is not None]
    fill = (median(available) if numeric else mode(available)) if available else None
    methods = {"training_statistic": [fill] * len(test_rows)}
    if time_column:
        combined = training_rows + test_rows
        methods["causal_past"] = temporal_fill(combined, train + masked, time_column=time_column, group_column=group_column)[len(train):]
        if numeric:
            methods["offline_linear"] = temporal_fill(combined, train + masked, time_column=time_column, group_column=group_column, method="linear")[len(train):]
    if neighbors is not None:
        if not numeric:
            raise ValueError("spatial reconstruction requires a numeric measurement")
        methods["offline_neighbors"] = reconstruct_with_neighbors(
            training_rows + test_rows, train + masked, time_column=time_column,
            group_column=group_column, neighbors=neighbors,
        )[len(train):]
    scores = {}
    for name, predictions in methods.items():
        by_group = defaultdict(list)
        for index in selected:
            if predictions[index] is not None:
                group = str(test_rows[index].get(group_column)) if group_column else ""
                value = abs(observed[index] - predictions[index]) if numeric else observed[index] == predictions[index]
                by_group[group].append(value)
        met = [value for group in by_group.values() for value in group]
        scores[name] = {"metric": "mae" if numeric else "accuracy", "value": mean(met) if met else None,
                        "filled": len(met), "unresolved": len(selected) - len(met),
                        "group_scores": [{"support": len(group), "value": mean(group)}
                                         for group in by_group.values() if group_column and len(group) >= 5]}
    return {
        "column": column, "seed": seed, "strategy": strategy, "masked_indices": sorted(selected),
        "original_mask": missingness_profile(test_rows, column, numeric=numeric, sentinels=sentinels)["mask"],
        "training_fill": fill, "methods": scores,
    }
