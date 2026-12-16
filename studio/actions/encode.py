"""Encoding-vocabulary actions: frequency counts, out-of-fold target encode, interactions.

Wave 12 C (R2_FEATURE_ENGINEERING_ENCODINGS.md §7 — the ranked build order;
the product owner's #1 priority: "feature engineering is THE most important
thing"). R2's audit: the math already lived in ``studio/encoding.py``
(entity-grouped OOF-TE, empirical-Bayes smoothing, counts, rare pooling) but
none of it was an ACTION — the 34-action registry had no
``target_encode``/``frequency_encode``/``interaction`` entry, so ``prep``
could never express the winner notebooks' vocabulary:

* **frequency_encode** (build #1) — the count map the Criteo 2014 winner
  tagged ("<10 occurrences -> special value", +0.0005 [V]) and Deotte made a
  first-class technique ("Frequency encoding is a powerful technique that
  allows LGBM to see whether column values are rare or common" [V, IEEE-CIS
  1st]). Our own campaign measured **+0.01236 AUC from count features alone
  on CTP** (KC14 §CTP) — the single biggest cheap win in the registry.
* **target_encode** (build #2) — the Encoder's OOF-TE exposed as an action.
  The leak contract is ENFORCED, not advised: naive (global-fit) target
  encoding is the worst-documented leakage mechanism in the literature
  (+2.42 mean AUC inflation, 95% CI 0.62-4.89 — Sharma 2026,
  arXiv:2611.18598 [V]; scikit-learn's own demo: train 0.858 vs test 0.634
  without cross-fitting [V]), so a non-OOF request is a REFUSAL with that
  citation, and every produced column passes through the existing TE
  fingerprint screens (the value signature the screens key on cannot match
  out-of-fold values — that is the construction).
* **interaction_features** (build #3) — the Allstate 2016 winner's move
  ("my best single model is an XGBoost with the two-way interactions reported
  on the forum along with some chosen three, four, five and seven-way
  interactions" [V]) plus OpenFE's numeric operators and Deotte's
  groupby-aggregate family, as EXPLICIT deterministic pairs with a budget
  cap (the OpenFE discipline: candidate generation must be bounded and the
  bound disclosed — the budget-walled search itself is the trainer's
  ``interaction_search``, never a silent prep side effect).

Target-free by construction where the vocabulary is target-free (counts,
concat, arithmetic, group stats over NON-target values); every
target-involving aggregate is TE and belongs to ``target_encode``'s contract
wholesale. Deterministic and replay-recorded: the action is a pure function
of (rows, params), and the lineage records the params — fold seed included.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from studio.actions._util import (
    as_number,
    code_lines,
    columns_of,
    py,
    require_column,
    require_columns,
)
from studio.actions.registry import REGISTER
from studio.encoding import out_of_fold_target_encode

#: The missing level key — the Encoder's own convention (missing-as-level
#: rides along with every encoding action; R2 §7 fold-in note).
_MISSING = "__missing__"
#: The rare-pool bucket — the Encoder's own ``__rare__`` (rare levels pool).
_RARE = "__rare__"

#: The leak citation carried by every refusal in this module (Sharma 2026,
#: arXiv:2611.18598: "global target encoding increased ROC-AUC by 2.42
#: percentage points on average (95% cluster-bootstrap CI 0.62-4.89)" [V];
#: the sklearn cross-fitting demo's train 0.858 vs test 0.634 [V]).
_NAIVE_TE_REFUSAL = (
    "target_encode: 'folds' must be >= 2 — a global (non-OOF) target encoding is REFUSED: "
    "in-loop target encoding inflated ROC-AUC by +2.42 points on average (95% CI 0.62-4.89; "
    "Sharma 2026, arXiv:2611.18598) and scikit-learn's own demo measures train 0.858 vs "
    "test 0.634 without cross-fitting — every train row must be encoded by a map fitted "
    "on the OTHER folds (the default folds=5, entity-grouped when 'group' is declared)"
)


def _level_key(value: Any) -> str:
    """The stable level key: ``str(value)`` with missing cells as their own level."""
    if value is None:
        return _MISSING
    text = str(value)
    return text if text.strip() else _MISSING


def _action_target_values(rows: list[dict], target: str) -> list[float]:
    """Parse the target column the Encoder's way: numeric, or binary labels -> 0/1.

    A >2-level string target raises (the Encoder's own contract — multiclass
    TE needs per-class statistics, which this vocabulary does not create).
    """
    raw = [row.get(target) for row in rows]
    numbers = [as_number(value) for value in raw]
    parsed = [value for value in numbers if value is not None]
    if len(parsed) == len([value for value in raw if value is not None]) and parsed:
        return [float("nan") if value is None else float(value) for value in numbers]
    levels = sorted({str(value) for value in raw if value is not None and str(value).strip()})
    if len(levels) != 2:
        raise ValueError(
            f"target_encode: target {target!r} must be numeric or binary "
            f"(got {len(levels)} string levels; the Encoder's own contract — multiclass "
            "target encoding needs per-class statistics this action does not create)"
        )
    return [float("nan") if value is None else float(str(value) == levels[1]) for value in raw]


@REGISTER(
    "frequency_encode",
    "transform",
    "Frequency (count) encode",
    "Per column, append {col}_count: how often the row's level occurs in the data (missing cells count as their own level; unseen levels would count 0 — the train-fitted map's serving rule). With min_count (the Criteo 2014 winner's tag threshold: 'categorical features ... appear less than 10 times are transformed into a special value', +0.0005 [V]) also append {col}_grouped: levels below the threshold pooled into __rare__. Target-free by construction (KC14 §CTP: +0.01236 AUC from count features alone on CTP; Deotte: 'allows LGBM to see whether column values are rare or common' [V]).",
    {
        "type": "object",
        "properties": {
            "columns": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Categorical columns to count-encode",
            },
            "min_count": {
                "type": "integer",
                "minimum": 1,
                "description": "Criteo tag threshold: also emit {col}_grouped with levels seen fewer than this many times pooled into __rare__ (default: off)",
            },
        },
        "required": ["columns"],
    },
)
class FrequencyEncode:
    """The count map, exposed (wave 12 C, R2 build #1 — the +0.01236 AUC move).

    ``{col}_count`` is the observed frequency of the row's level; missing
    cells are their own ``__missing__`` level (the Encoder's convention), so
    a missing cell gets the missing-level count, never a silent 0. With
    ``min_count`` the companion ``{col}_grouped`` column pools levels below
    the threshold into ``__rare__`` — the Criteo winner's special tag, the
    AutoGluon "Other" bucket and the Encoder's ``rare_min`` pooling, one
    vocabulary. Deterministic: a ``Counter`` over level keys (order-free).
    Output collisions raise; input rows are never mutated."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        columns = params.get("columns")
        min_count = params.get("min_count")
        if min_count is not None and (not isinstance(min_count, int) or isinstance(min_count, bool)
                                      or min_count < 1):
            raise ValueError(f"frequency_encode: 'min_count' must be an integer >= 1, got {min_count!r}")
        if not rows:
            return []
        cols = columns_of(rows)
        columns = require_columns(cols, columns, "frequency_encode")
        outputs = [f"{column}_count" for column in columns]
        if min_count is not None:
            outputs += [f"{column}_grouped" for column in columns]
        collisions = [name for name in outputs if name in cols]
        if collisions:
            raise ValueError(f"frequency_encode: output column(s) {collisions} already exist")
        counts: dict[str, Counter[str]] = {}
        for column in columns:
            counts[column] = Counter(_level_key(row.get(column)) for row in rows)
        out = []
        for row in rows:
            new_row = dict(row)
            for column in columns:
                key = _level_key(row.get(column))
                new_row[f"{column}_count"] = float(counts[column][key])
                if min_count is not None:
                    # The Encoder's own rule (encoding.py's {col}_grouped):
                    # levels below the threshold pool into __rare__ — the
                    # __missing__ level included (missing-as-level rides the
                    # same threshold, never a special case).
                    new_row[f"{column}_grouped"] = (key if counts[column][key] >= min_count
                                                    else _RARE)
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        columns = list(params.get("columns") or [])
        min_count = params.get("min_count")
        body = []
        for column in columns:
            body.append(f"_levels = df[{py(column)}].map(_level_key)")
            body.append(f"_counts = _levels.value_counts()")
            body.append(f"df[{py(f'{column}_count')}] = _levels.map(_counts).fillna(0)")
            if min_count is not None:
                body.append(f"_kept = set(_counts[_counts >= {int(min_count)}].index)")
                body.append(f"df[{py(f'{column}_grouped')}] = _levels.where(_levels.isin(_kept), '__rare__')")
            body.append("del _levels, _counts" + (", _kept" if min_count is not None else ""))
        header = code_lines("frequency_encode", ctx)
        # _level_key is this module's own helper; the snippet carries it inline.
        return "\n".join(header + [
            "def _level_key(v):",
            "    return '__missing__' if v is None or not str(v).strip() else str(v)",
            *body,
        ])


@REGISTER(
    "target_encode",
    "transform",
    "Target encode (out-of-fold)",
    "Per column, append {col}_te: the smoothed target mean of the row's level, fitted OUT-OF-FOLD — every row is encoded by a map fitted on the other folds (entity-grouped when 'group' is declared; empirical-Bayes smoothing, scikit-learn smooth='auto' semantics; unseen levels fall back to the prior). A global (non-OOF) fit is REFUSED: in-loop target encoding inflated ROC-AUC by +2.42 points on average (95% CI 0.62-4.89; Sharma 2026, arXiv:2611.18598 [V]); scikit-learn's demo measures train 0.858 vs test 0.634 without cross-fitting [V]. The version-level convention (the sklearn fit_transform contract) encodes every row of THIS dataset out-of-fold; for strict train/test partition discipline use the trainer's target_encode arm, which fits the maps on the inner-train rows only. The fold seed is recorded in the lineage params and the produced columns pass through the existing TE-fingerprint screens (correct OOF values cannot match the per-level label-mean signature — the screens stay green by construction, and a target that IS an oracle still gets caught).",
    {
        "type": "object",
        "properties": {
            "columns": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Categorical columns to target-encode",
            },
            "target": {"type": "string", "description": "Numeric or binary target column"},
            "folds": {
                "type": "integer",
                "minimum": 2,
                "description": "Out-of-fold count (default 5). A global fit (folds < 2) is REFUSED with the leak citation",
            },
            "group": {
                "type": "string",
                "description": "Entity column: folds never split it (row i's own label must not leak through its own group mean)",
            },
            "smooth": {
                "description": "'auto' (default; empirical-Bayes m = var_level/var_target, scikit-learn smooth='auto') or a fixed smoothing weight m >= 0",
            },
            "seed": {"type": "integer", "description": "Fold permutation seed (recorded for replay; default 0)"},
        },
        "required": ["columns", "target"],
    },
)
class TargetEncode:
    """The Encoder's OOF-TE as a prep action (wave 12 C, R2 build #2).

    The §2.4 contract is enforced in code, not prose: entity-grouped folds
    (``group`` declared -> whole entities per fold), empirical-Bayes
    smoothing via the shared :func:`studio.encoding.out_of_fold_target_encode`
    (the trainer's TE arm and this action can never disagree about the math),
    prior fallback for levels unseen in a fold's fitting rows, and the
    REFUSAL — ``folds < 2`` (a global fit) raises with the +2.42 AUC leak
    citation instead of encoding. The target must be numeric or binary (the
    Encoder's own rule). Deterministic in (rows, params): the seeded fold
    permutation is a pure function of the seed, and the seed travels in the
    lineage entry's params."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        columns = params.get("columns")
        target = params.get("target")
        folds = params.get("folds", 5)
        group = params.get("group")
        smooth = params.get("smooth")
        seed = params.get("seed", 0)
        if not isinstance(folds, int) or isinstance(folds, bool) or folds < 2:
            raise ValueError(_NAIVE_TE_REFUSAL)
        if smooth is not None and smooth != "auto":
            if not isinstance(smooth, (int, float)) or isinstance(smooth, bool) or smooth < 0:
                raise ValueError(f"target_encode: 'smooth' must be 'auto' or a number >= 0, got {smooth!r}")
            smooth = float(smooth)
        else:
            smooth = None
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"target_encode: 'seed' must be an integer, got {seed!r}")
        if not rows:
            return []
        cols = columns_of(rows)
        columns = require_columns(cols, columns, "target_encode")
        require_column(cols, target, "target_encode", param="target")
        if group is not None:
            require_column(cols, group, "target_encode", param="group")
        if target in columns:
            raise ValueError(f"target_encode: target {target!r} cannot encode itself")
        outputs = [f"{column}_te" for column in columns]
        collisions = [name for name in outputs if name in cols]
        if collisions:
            raise ValueError(f"target_encode: output column(s) {collisions} already exist")
        y = _action_target_values(rows, target)
        group_keys = ([_level_key(row.get(group)) for row in rows] if group is not None else None)
        out = []
        encoded: dict[str, list[float]] = {}
        for column in columns:
            keys = [_level_key(row.get(column)) for row in rows]
            encoded[column] = [float(value) for value in out_of_fold_target_encode(
                keys, y, group_keys=group_keys, folds=folds, seed=seed, smooth=smooth)]
        for index, row in enumerate(rows):
            new_row = dict(row)
            for column in columns:
                new_row[f"{column}_te"] = encoded[column][index]
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        columns = list(params.get("columns") or [])
        target = params.get("target")
        folds = int(params.get("folds", 5))
        smooth = params.get("smooth", "auto")
        seed = int(params.get("seed", 0))
        smooth_arg = '"auto"' if smooth in (None, "auto") else repr(float(smooth))
        body = ["from sklearn.preprocessing import TargetEncoder"]
        for column in columns:
            body.extend([
                f"_enc = TargetEncoder(smooth={smooth_arg}, cv={folds}, shuffle=True, random_state={seed})",
                (f"df[{py(f'{column}_te')}] = _enc.fit_transform(df[[{py(column)}]], "
                 f"pd.to_numeric(df[{py(target)}], errors='coerce'))"),
            ])
        return "\n".join(code_lines("target_encode", ctx) + body)


#: The arithmetic pair operators (OpenFE's binary-operator set: "binary
#: operators, (such as x, ÷, ...)" [V, ICML 2023]).
_INTERACTION_OPS = ("multiply", "divide")
#: The groupby-aggregate stats (Deotte: "The most powerful feature engineering
#: technique is groupby aggregations" [V, Backpack S5E2 1st]).
_GROUP_AGG_STATS = ("mean", "std", "count", "nunique")


def interaction_level(value: Any) -> str:
    """One member's contribution to a concat interaction (missing-as-level)."""
    return _level_key(value)


@REGISTER(
    "interaction_features",
    "transform",
    "Interaction features",
    "Explicit interaction pairs, deterministic and budget-capped: a pair whose member columns are all numeric emits the arithmetic ops (multiply, divide — OpenFE's binary operators); any non-numeric member makes the pair a categorical CONCAT ({a}__cat__{b} — the Allstate winner's 2/3-way interaction move; concat columns are ordinary categoricals downstream and inherit the trainer's categorical arbitration). Optional group_aggs append {value}_by_{by}_{stat} (mean/std/count/nunique) — groupby aggregations over NON-target value columns; a target-aggregate is target encoding and belongs to target_encode's OOF contract (the TE-fingerprint screens catch an in-loop groupby-target mean by construction). max_outputs is the budget: a request generating more outputs is REFUSED with the count (OpenFE discipline — generation must be bounded, the bound disclosed).",
    {
        "type": "object",
        "properties": {
            "pairs": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3},
                "description": "Explicit pairs (or 3-way concat triples) of existing columns",
            },
            "ops": {
                "type": "array",
                "items": {"type": "string", "enum": list(_INTERACTION_OPS)},
                "description": "Arithmetic ops for all-numeric pairs (default: both)",
            },
            "group_aggs": {
                "type": "array",
                "description": "Groupby aggregates: [{'value': numeric col, 'by': any col, 'stats': ['mean', 'std', 'count', 'nunique']}]",
            },
            "max_outputs": {
                "type": "integer",
                "minimum": 1,
                "maximum": 64,
                "description": "Budget cap on generated output columns (default 16; a larger request is refused with the count)",
            },
        },
        "required": ["pairs"],
    },
)
class InteractionFeatures:
    """The winner's interaction vocabulary as explicit prep pairs (wave 12 C, fix 3).

    Pairs are EXPLICIT (the operator names the columns — the prep layer's
    deterministic-replay philosophy); the SEARCHED variant is the trainer's
    ``interaction_search`` (inner-CV, budget-capped, disclosed in the run
    report) — never a silent prep side effect. Numeric classification rule:
    a pair is arithmetic iff EVERY member column parses numerically on every
    non-null cell; otherwise it is a concat. Concat emits one column per
    pair ('__' between members, missing members as '__missing__');
    arithmetic emits one column per op. Group aggregates map over the whole
    input (target-free by construction — the map is a function of the data,
    not the labels). Output collisions raise; input rows are never
    mutated."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        pairs = params.get("pairs")
        ops = params.get("ops")
        group_aggs = params.get("group_aggs")
        max_outputs = params.get("max_outputs", 16)
        if not isinstance(max_outputs, int) or isinstance(max_outputs, bool) or not 1 <= max_outputs <= 64:
            raise ValueError(f"interaction_features: 'max_outputs' must be an integer in 1..64, got {max_outputs!r}")
        if ops is None:
            ops = list(_INTERACTION_OPS)
        if not isinstance(ops, (list, tuple)) or not ops or any(op not in _INTERACTION_OPS for op in ops):
            raise ValueError(f"interaction_features: 'ops' must be a non-empty list from {_INTERACTION_OPS}")
        ops = list(dict.fromkeys(ops))
        if not rows:
            return []
        cols = columns_of(rows)
        if not isinstance(pairs, (list, tuple)) or not pairs:
            raise ValueError("interaction_features: 'pairs' must be a non-empty list of 2-3 column lists")
        plans: list[tuple[str, tuple[str, ...], str]] = []  # (name, columns, kind)
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or not 2 <= len(pair) <= 3:
                raise ValueError(f"interaction_features: each pair needs 2-3 columns, got {pair!r}")
            pair = require_columns(cols, list(pair), "interaction_features", param="pairs")
            observed = any(row.get(column) is not None for row in rows for column in pair)
            numeric_pair = (len(pair) == 2 and observed and all(
                as_number(row.get(column)) is not None
                for row in rows for column in pair if row.get(column) is not None
            ))
            if numeric_pair:
                # numeric x,/ pairs (OpenFE's binary operators) — 2-way only;
                # 3-way interactions are the concat family.
                for op in ops:
                    joiner = "x" if op == "multiply" else "div"
                    plans.append((f"{pair[0]}__{joiner}__{pair[1]}", (pair[0], pair[1]), op))
            else:
                plans.append((f"{'__cat__'.join(pair)}", tuple(pair), "concat"))
        agg_plans: list[tuple[str, str, str, str]] = []  # (name, value, by, stat)
        for entry in (group_aggs or []):
            if not isinstance(entry, dict) or not entry.get("value") or not entry.get("by"):
                raise ValueError(f"interaction_features: each group_aggs entry needs 'value' and 'by', got {entry!r}")
            value = require_column(cols, entry["value"], "interaction_features", param="group_aggs.value")
            by = require_column(cols, entry["by"], "interaction_features", param="group_aggs.by")
            stats = entry.get("stats") or list(_GROUP_AGG_STATS)
            if not isinstance(stats, (list, tuple)) or not stats or any(s not in _GROUP_AGG_STATS for s in stats):
                raise ValueError(f"interaction_features: 'stats' must be a non-empty list from {_GROUP_AGG_STATS}")
            for stat in dict.fromkeys(stats):
                agg_plans.append((f"{value}_by_{by}_{stat}", value, by, stat))
        total = len(plans) + len(agg_plans)
        if total > max_outputs:
            raise ValueError(
                f"interaction_features: the request generates {total} output columns, over the "
                f"max_outputs budget of {max_outputs} — narrow the request (fewer pairs/ops/stats) or "
                "raise the cap deliberately: OpenFE's own discipline is bounded, disclosed candidate "
                "generation (the trainer's interaction_search is the budgeted search path)"
            )
        outputs = [name for name, _, _ in plans] + [name for name, _, _, _ in agg_plans]
        collisions = [name for name in outputs if name in cols]
        if collisions:
            raise ValueError(f"interaction_features: output column(s) {collisions} already exist")
        # The group-aggregate maps: value stats per by-key over the input rows.
        tables: dict[str, dict[str, list[float]]] = {}
        for _, value, by, _ in agg_plans:
            if f"{value}|{by}" in tables:
                continue
            buckets: dict[str, list[float]] = defaultdict(list)
            for row in rows:
                number = as_number(row.get(value))
                if number is not None:
                    buckets[_level_key(row.get(by))].append(number)
            tables[f"{value}|{by}"] = dict(buckets)
        out = []
        for row in rows:
            new_row = dict(row)
            for name, columns, kind in plans:
                if kind == "concat":
                    new_row[name] = "__".join(interaction_level(row.get(column)) for column in columns)
                else:
                    first = as_number(row.get(columns[0]))
                    second = as_number(row.get(columns[1]))
                    if kind == "multiply":
                        new_row[name] = None if first is None or second is None else first * second
                    else:  # divide
                        new_row[name] = (None if first is None or second in (None, 0.0)
                                         else first / second)
            for name, value, by, stat in agg_plans:
                bucket = tables[f"{value}|{by}"].get(_level_key(row.get(by)))
                if bucket is None:
                    new_row[name] = 0.0 if stat in ("count", "nunique") else None
                elif stat == "mean":
                    new_row[name] = sum(bucket) / len(bucket)
                elif stat == "std":
                    mean = sum(bucket) / len(bucket)
                    new_row[name] = (sum((value_ - mean) ** 2 for value_ in bucket) / len(bucket)) ** 0.5
                elif stat == "count":
                    new_row[name] = float(len(bucket))
                else:  # nunique
                    new_row[name] = float(len(set(bucket)))
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        pairs = list(params.get("pairs") or [])
        ops = list(dict.fromkeys(params.get("ops") or list(_INTERACTION_OPS)))
        header = code_lines("interaction_features", ctx) + [
            "def _numeric(col):",
            "    parsed = pd.to_numeric(col, errors='coerce')",
            "    return parsed.notna().any() and parsed.notna().sum() == col.notna().sum()",
        ]
        body: list[str] = []
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or not 2 <= len(pair) <= 3:
                continue
            if len(pair) == 2:
                first, second = pair
                body.append(f"if _numeric(df[{py(first)}]) and _numeric(df[{py(second)}]):")
                if "multiply" in ops:
                    body.append(f"    df[{py(f'{first}__x__{second}')}] = "
                                f"pd.to_numeric(df[{py(first)}], errors='coerce') * "
                                f"pd.to_numeric(df[{py(second)}], errors='coerce')")
                if "divide" in ops:
                    body.append(f"    df[{py(f'{first}__div__{second}')}] = "
                                f"pd.to_numeric(df[{py(first)}], errors='coerce') / "
                                f"pd.to_numeric(df[{py(second)}], errors='coerce').replace(0, np.nan)")
                body.append("else:")
                body.append(f"    df[{py('__cat__'.join(pair))}] = "
                            f"df[{py(pair[0])}].astype(str) + '__' + df[{py(pair[1])}].astype(str)")
            else:
                joined = " + '__' + ".join(f"df[{py(column)}].astype(str)" for column in pair)
                body.append(f"df[{py('__cat__'.join(pair))}] = {joined}")
        return "\n".join(header + body)
