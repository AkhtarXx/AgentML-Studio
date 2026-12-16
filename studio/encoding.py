"""Train-fitted feature encoders: count, out-of-fold target, rare grouping, missing flags, group-relative.

    from studio import Encoder
    enc = Encoder(target="churned", group="customer_id", group_by=["merchant"], values=["amount"])
    train2 = enc.fit_transform(train)      # target encoding is out-of-fold on train rows
    test2 = enc.transform(test)            # every mapping learned on train only
    enc.save("encoder.json"); Encoder.load("encoder.json").transform(new_rows)

Sources (see docs/research_eda_feature_engineering.md): smoothed target encoding with empirical-Bayes
``m = var_c / var_all`` and cross-fitting (scikit-learn TargetEncoder; Kuhn & Johnson ch. 5);
count encoding and group aggregations relative to the group (Deotte, NVIDIA Kaggle Grandmaster
posts); infrequent-category pooling (scikit-learn OneHotEncoder); missing indicators
(Kuhn & Johnson ch. 8).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_RARE = "__rare__"


def _pandas():
    try:
        import pandas as pd
    except ImportError:
        raise ValueError("encoders need pandas: pip install -e '.[notebook]'") from None
    return pd


@dataclass
class Encoder:
    target: str | None = None
    group: str | None = None                 # entity column: target-encoding folds never split it
    categorical: list[str] | None = None     # default: text/category columns with 2..5000 levels
    group_by: list[str] = field(default_factory=list)
    values: list[str] = field(default_factory=list)
    rare_min: float = 0.01                   # share of train rows below which a level is "rare"
    folds: int = 5
    seed: int = 0
    state: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ fitting
    def fit(self, train: Any) -> Encoder:
        pd = _pandas()
        frame = pd.DataFrame(train)
        skip = {self.target, self.group}
        from studio.shift import _as_epoch

        # Default categoricals: text columns that are neither dates nor per-row ids.
        cats = self.categorical if self.categorical is not None else [
            c for c in frame.columns
            if c not in skip and not pd.api.types.is_numeric_dtype(frame[c])
            and not pd.api.types.is_datetime64_any_dtype(frame[c]) and 2 <= frame[c].nunique() <= 5000
            and frame[c].nunique() <= 0.5 * len(frame) and _as_epoch(frame[c]) is None
        ]
        n = len(frame)
        state: dict[str, Any] = {"categorical": cats, "count": {}, "rare": {}, "target": {},
                                 "missing": [c for c in frame.columns if c not in skip and frame[c].isna().any()],
                                 "groups": {}}
        for column in cats:
            levels = frame[column].astype("string").fillna("__missing__")
            counts = levels.value_counts()
            state["count"][column] = {str(k): int(v) for k, v in counts.items()}
            state["rare"][column] = sorted(str(k) for k, v in counts.items() if v >= max(1, self.rare_min * n))
        if self.target is not None:
            y = self._target_values(frame)
            state["target_kind"] = "binary" if set(np.unique(y[~np.isnan(y)])) <= {0.0, 1.0} else "numeric"
            for column in cats:
                state["target"][column] = _target_map(frame[column].astype("string").fillna("__missing__"), y)
        for key in self.group_by:
            for value in self.values:
                numbers = pd.to_numeric(frame[value], errors="coerce")
                stats = numbers.groupby(frame[key].astype("string")).agg(["mean", "std", "count"])
                state["groups"][f"{value}|{key}"] = {
                    str(k): [None if pd.isna(m) else float(m), None if pd.isna(s) else float(s), int(c)]
                    for k, (m, s, c) in stats.iterrows()
                }
        self.state = state
        return self

    def _target_values(self, frame: Any) -> Any:
        pd = _pandas()
        raw = frame[self.target]
        numeric = pd.to_numeric(raw, errors="coerce")
        if numeric.notna().sum() == raw.notna().sum():
            return numeric.to_numpy(dtype=float)
        levels = sorted(raw.dropna().astype(str).unique())
        if len(levels) != 2:
            raise ValueError("target encoding needs a numeric or binary target")
        return (raw.astype(str) == levels[1]).where(raw.notna()).to_numpy(dtype=float)

    def fit_transform(self, train: Any) -> Any:
        """Fit on ``train`` and return it encoded; target encodings for these rows are out-of-fold."""
        pd = _pandas()
        frame = pd.DataFrame(train)
        self.fit(frame)
        out = self.transform(frame)
        if self.target is not None and self.state["categorical"]:
            y = self._target_values(frame)
            for column in self.state["categorical"]:
                out[f"{column}_te"] = _out_of_fold(frame, column, y, self.group, self.folds, self.seed)
        return out

    # ------------------------------------------------------------------ applying
    def transform(self, data: Any) -> Any:
        """Apply train-learned mappings; unseen levels get the count 0, the rare bucket, the prior."""
        if not self.state:
            raise ValueError("call fit or fit_transform first")
        pd = _pandas()
        frame = pd.DataFrame(data).copy()
        new: dict[str, Any] = {}
        for column in self.state["categorical"]:
            if column not in frame:
                raise ValueError(f"column {column!r} is missing")
            levels = frame[column].astype("string").fillna("__missing__")
            new[f"{column}_count"] = levels.map(self.state["count"][column]).fillna(0).astype(float)
            kept = set(self.state["rare"][column])
            new[f"{column}_grouped"] = levels.where(levels.isin(kept), _RARE)
            if column in self.state["target"]:
                mapping = self.state["target"][column]
                new[f"{column}_te"] = levels.map(mapping["levels"]).astype(float).fillna(mapping["prior"])
        for column in self.state["missing"]:
            if column in frame:
                new[f"{column}_missing"] = frame[column].isna().astype(int)
        for name, table in self.state["groups"].items():
            value, key = name.split("|")
            numbers = pd.to_numeric(frame[value], errors="coerce")
            keys = frame[key].astype("string")
            mean = keys.map({k: v[0] for k, v in table.items()}).astype(float)
            std = keys.map({k: v[1] for k, v in table.items()}).astype(float)
            new[f"{value}_{key}_mean"] = mean
            new[f"{value}_minus_{key}_mean"] = numbers - mean
            new[f"{value}_z_in_{key}"] = (numbers - mean) / std.where(std > 0)
            new[f"{value}_div_{key}_mean"] = numbers / mean.where(mean != 0)
            new[f"{key}_count_rows"] = keys.map({k: v[2] for k, v in table.items()}).fillna(0).astype(float)
        return pd.concat([frame, pd.DataFrame(new, index=frame.index)], axis=1)

    @property
    def new_columns(self) -> list[str]:
        names = []
        for column in self.state.get("categorical", []):
            names += [f"{column}_count", f"{column}_grouped"]
            if column in self.state.get("target", {}):
                names.append(f"{column}_te")
        names += [f"{c}_missing" for c in self.state.get("missing", [])]
        for name in self.state.get("groups", {}):
            value, key = name.split("|")
            names += [f"{value}_{key}_mean", f"{value}_minus_{key}_mean", f"{value}_z_in_{key}",
                      f"{value}_div_{key}_mean", f"{key}_count_rows"]
        return list(dict.fromkeys(names))

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        config = {k: getattr(self, k) for k in ("target", "group", "categorical", "group_by", "values",
                                                 "rare_min", "folds", "seed", "state")}
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> Encoder:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def _target_map(levels: Any, y: Any, smooth: float | None = None) -> dict[str, Any]:
    """Smoothed mean per level: lambda = n/(m+n), m = var_level/var_all (scikit-learn smooth='auto').

    Wave 12 C: pandas-free (the shared math for the Encoder, the ``target_encode``
    prep action and the trainer's TE arm — one vocabulary, one implementation).
    ``smooth=None`` keeps the empirical-Bayes m (scikit-learn ``smooth='auto'``);
    a fixed number pins m — the Micci-Barreca k/f convention (category_encoders'
    ``min_samples_leaf``/``smoothing`` pair).
    """
    y = np.asarray(y, dtype=float)
    keys = [str(value) for value in levels]
    keep = ~np.isnan(y)
    y, keys = y[keep], [key for key, keep_key in zip(keys, keep) if keep_key]
    prior = float(np.mean(y)) if len(y) else 0.0
    tau2 = float(np.var(y)) if len(y) > 1 else 0.0
    buckets: dict[str, list[float]] = {}
    for key, value in zip(keys, y):
        buckets.setdefault(key, []).append(float(value))
    mapping = {}
    for key, block in buckets.items():
        numbers = np.asarray(block)
        n = len(block)
        if smooth is None:
            sigma2 = float(np.var(numbers)) if n > 1 else 0.0
            m = sigma2 / tau2 if tau2 > 0 else 0.0
        else:
            m = float(smooth)
        lam = n / (m + n)
        mapping[key] = lam * float(np.mean(numbers)) + (1 - lam) * prior
    return {"prior": prior, "levels": mapping}


def out_of_fold_target_encode(keys: Any, y: Any, *, group_keys: Any = None, folds: int = 5,
                              seed: int = 0, smooth: float | None = None) -> np.ndarray:
    """The shared OOF-TE core: each row is encoded by a map fitted on the OTHER folds.

    Wave 12 C (R2 §2.4 contract, one implementation for every consumer — the
    Encoder, the ``target_encode`` action, the trainer's TE arm):

    * entity-grouped folds when ``group_keys`` is given — a group/entity is
      never split across folds (else row i's own label leaks through its own
      group mean);
    * the SAME seeded permutation the Encoder always used (row mode:
      ``default_rng(seed).permutation(n) % folds``; group mode: the
      permutation of first-seen unique group keys);
    * empirical-Bayes smoothing via :func:`_target_map` (or a fixed ``smooth``);
    * prior fallback for levels unseen in a fold's fitting rows.

    Pure numpy/stdlib — no pandas (the trainer's minimal environment and the
    action layer import this exact math; the sklearn-equivalence regression
    pins the smoothing semantics).
    """
    keys = [str(value) for value in keys]
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    if group_keys is not None:
        grouped = [str(value) for value in group_keys]
        unique = list(dict.fromkeys(grouped))  # first-seen order (the .unique() convention)
        fold_of = dict(zip(unique, (rng.permutation(len(unique)) % folds).tolist()))
        fold = np.asarray([fold_of[key] for key in grouped])
    else:
        fold = rng.permutation(len(keys)) % folds
    out = np.empty(len(keys))
    keys_array = np.asarray(keys, dtype=object)
    for held_fold in range(folds):
        held = fold == held_fold
        mapping = _target_map(keys_array[~held], y[~held], smooth)
        levels = mapping["levels"]
        out[held] = [levels.get(key, mapping["prior"]) for key in keys_array[held]]
    return out


def _out_of_fold(frame: Any, column: str, y: Any, group: str | None, folds: int, seed: int) -> Any:
    """Each train row is encoded by a map fitted on the other folds (whole entities per fold)."""
    pd = _pandas()
    levels = frame[column].astype("string").fillna("__missing__")
    group_keys = (frame[group].astype("string").fillna("__missing__") if group is not None else None)
    encoded = out_of_fold_target_encode(levels, y, group_keys=group_keys, folds=folds, seed=seed)
    return pd.Series(encoded, index=frame.index)
