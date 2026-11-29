"""Split action: leakage-safe train/test splitting.

This is the platform's differentiator: group splits NEVER split a group
across train and test, and time splits are strictly chronological (train =
earlier rows). apply_fn returns only the side named by 'keep'; the executor
stores the returned rows as a new version.
"""
from __future__ import annotations

import random
from datetime import datetime
from typing import Any

from studio.actions._util import (
    as_number,
    code_lines,
    columns_of,
    hashable,
    list_literal,
    parse_datetime,
    py,
    require_column,
)
from studio.actions.registry import REGISTER

_SPLIT_METHODS = ("random_seed", "strided")
_SPLIT_ALIASES = {"random": "random_seed", "stratified_strided": "strided"}


@REGISTER(
    "split_train_test",
    "split",
    "Split train/test",
    "Leakage-safe train/test split; apply_fn returns one side ('keep': train|test). group_column: whole groups go to one side, never split. time_column: chronological split, train = earliest rows. Otherwise method random_seed or strided splits rows.",
    {
        "type": "object",
        "properties": {
            "test_fraction": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
            "keep": {"type": "string", "enum": ["train", "test"]},
            "method": {
                "type": "string",
                "enum": ["random_seed", "strided", "random", "stratified_strided"],
                "description": "Row split method (ignored for time_column splits)",
            },
            "seed": {"type": "integer"},
            "group_column": {
                "type": ["string", "null"],
                "description": "Split by group: a group is never split across both sides",
            },
            "time_column": {
                "type": ["string", "null"],
                "description": "Chronological split: train = earliest rows, test = latest",
            },
        },
        "required": ["test_fraction", "keep"],
    },
)
class SplitTrainTest:
    """Train/test split returning the 'keep' side.

    - group_column set: groups (by first-seen order) are assigned whole to
      one side — a group NEVER spans train and test. strided takes every
      Nth group (N = round(1/test_fraction)); random_seed shuffles groups
      with random.Random(seed) and greedily fills the test side toward the
      row target. Group integrity takes precedence over the exact fraction.
    - time_column set: rows are ordered by parsed datetime (unparseable last)
      and the latest test_fraction share becomes the test side.
    - otherwise: random_seed shuffles row indices (deterministic via seed);
      strided assigns every Nth row to test, exact to round(fraction * n).

    Empty input returns []. Single-row datasets return that row for the side
    that owns it (round() semantics decide ownership)."""

    HARNESS_GUARDED = True

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        fraction = params.get("test_fraction")
        f = as_number(fraction)
        if f is None or not 0.0 < f < 1.0:
            raise ValueError(
                f"split_train_test: 'test_fraction' must be a number strictly between 0 and 1, got {fraction!r}"
            )
        keep = params.get("keep", "train")
        if keep not in ("train", "test"):
            raise ValueError(f"split_train_test: 'keep' must be 'train' or 'test', got {keep!r}")
        raw_method = params.get("method", "random_seed")
        method = _SPLIT_ALIASES.get(raw_method, raw_method) if isinstance(raw_method, str) else raw_method
        if method not in _SPLIT_METHODS:
            raise ValueError(
                f"split_train_test: 'method' must be one of {_SPLIT_METHODS} (aliases: "
                f"{sorted(_SPLIT_ALIASES)}), got {raw_method!r}"
            )
        seed = params.get("seed", 0)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"split_train_test: 'seed' must be an integer, got {seed!r}")
        group_column = params.get("group_column")
        time_column = params.get("time_column")
        if group_column is not None and time_column is not None:
            raise ValueError(
                "split_train_test: specify only one of 'group_column' and 'time_column'"
            )
        if not rows:
            return []
        n = len(rows)
        cols = columns_of(rows)
        if group_column is not None:
            require_column(cols, group_column, "split_train_test", param="group_column")
        if time_column is not None:
            require_column(cols, time_column, "split_train_test", param="time_column")
        if time_column is not None:
            train_idx, test_idx = self._time_split(rows, time_column, f)
        elif group_column is not None:
            test_idx = self._group_split(rows, group_column, f, method, seed)
            train_idx = [i for i in range(n) if i not in set(test_idx)]
        else:
            test_idx = self._plain_split(n, f, method, seed)
            train_idx = [i for i in range(n) if i not in set(test_idx)]
        if keep == "test":
            return [dict(rows[i]) for i in test_idx]
        return [dict(rows[i]) for i in train_idx]

    # -- split strategies ---------------------------------------------------

    @staticmethod
    def _plain_split(n: int, f: float, method: str, seed: int) -> list[int]:
        """Row-level split; test side holds exactly round(f * n) rows."""
        n_test = min(max(round(f * n), 0), n)
        if n_test == 0:
            return []
        if method == "random_seed":
            indices = list(range(n))
            random.Random(seed).shuffle(indices)
            return indices[:n_test]
        # strided: every Nth row to test, top-first, exact count
        step = max(1, round(n / n_test))
        picks = list(range(0, n, step))
        if len(picks) > n_test:
            picks = picks[:n_test]
        if len(picks) < n_test:
            chosen = set(picks)
            for i in range(n):
                if len(picks) >= n_test:
                    break
                if i not in chosen:
                    picks.append(i)
                    chosen.add(i)
        return picks

    @staticmethod
    def _group_split(
        rows: list[dict], group_column: str, f: float, method: str, seed: int
    ) -> list[int]:
        """Group-level split: every group lands wholly on one side."""
        sizes: dict[Any, int] = {}
        order: list[Any] = []
        for row in rows:
            key = hashable(row.get(group_column))
            if key not in sizes:
                sizes[key] = 0
                order.append(key)
            sizes[key] += 1
        if method == "strided":
            step = max(1, round(1 / f))
            test_groups = set(order[::step])
        else:  # random_seed: shuffle groups, greedily fill toward the row target
            shuffled = list(order)
            random.Random(seed).shuffle(shuffled)
            target = f * len(rows)
            test_groups = set()
            count = 0
            for key in shuffled:
                if count < target:
                    test_groups.add(key)
                    count += sizes[key]
        return [
            i for i, row in enumerate(rows)
            if hashable(row.get(group_column)) in test_groups
        ]

    @staticmethod
    def _time_split(rows: list[dict], time_column: str, f: float) -> tuple[list[int], list[int]]:
        """Chronological split: both sides come back in time order; rows with
        unparseable times sort last (they cannot claim to be 'earliest')."""
        n = len(rows)
        n_test = min(max(round(f * n), 0), n)
        parsed = [parse_datetime(row.get(time_column)) for row in rows]
        order = sorted(
            range(n),
            key=lambda i: (parsed[i] is None, parsed[i] if parsed[i] is not None else datetime.min, i),
        )
        return order[: n - n_test], order[n - n_test :]

    # -- code ---------------------------------------------------------------

    def code(self, params: dict, ctx: dict) -> str:
        f = params.get("test_fraction")
        keep = params.get("keep", "train")
        method = params.get("method", "random_seed")
        seed = params.get("seed", 0)
        group_column = params.get("group_column")
        time_column = params.get("time_column")
        lines = code_lines("split_train_test", ctx)
        if time_column is not None:
            lines.extend(
                [
                    f"df = df.sort_values({py(time_column)})",
                    f"n_test = round({f} * len(df))",
                    "test = df.tail(n_test)        # latest rows",
                    "train = df.head(len(df) - n_test)",
                ]
            )
        elif group_column is not None:
            lines.append(f"groups = df[{py(group_column)}].drop_duplicates()")
            if method == "strided":
                step = max(1, round(1 / f)) if f else 1
                lines.append(f"test_groups = set(groups.iloc[::{step}])")
            else:
                lines.append(
                    f"test_groups = set(groups.sample(frac={f}, random_state={seed}))"
                )
            lines.extend(
                [
                    f"test = df[df[{py(group_column)}].isin(test_groups)]   # a group is never split",
                    f"train = df[~df[{py(group_column)}].isin(test_groups)]",
                ]
            )
        elif method == "strided":
            lines.extend(
                [
                    f"n_test = round({f} * len(df))",
                    "step = max(1, round(len(df) / n_test))",
                    "test = df.iloc[::step]",
                    "train = df.drop(test.index)",
                ]
            )
        else:
            lines.extend(
                [
                    f"test = df.sample(frac={f}, random_state={seed})",
                    "train = df.drop(test.index)",
                ]
            )
        lines.append(f"df = {'train' if keep == 'train' else 'test'}  # keep={py(keep)}")
        return "\n".join(lines)
