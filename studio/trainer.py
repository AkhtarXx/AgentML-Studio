"""Deterministic baselines with validation-only model selection."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from itertools import groupby
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.profiler import _is_null, parse_dirty_numeric, profile_tabular_data
from libs.harness_core.sota_stats import (
    TRAIN_ONLY_TEST_COLUMNS_KEY,
    _column_name_is_entity_like,
    detect_in_loop_target_encodings,
)
from libs.harness_core.training_split import SplitManifest, build_split_manifest, split_warnings, verify_split_manifest
from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest
from studio.actions import parse_datetime
from studio.actions.derive import grouped_rolling_values, haversine_km
from studio.holdout_ledger import (
    TRAIN_FINAL_SCORING,
    VERIFY_REPLAY,
    consultation_reasons,
    record_consultation,
)
from studio.lineage import content_hash
from studio.missingness import _timestamp, cell_status


class Feature(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    # Fix wave 4 (R11 §4.3 / §6 item 3, KC7 3): the derived-feature vocabulary
    # the prep actions already expose (studio/actions/derive.py) joins the
    # trainer — hour_of_day / month (datetime_parts), haversine
    # (haversine_distance), abs_datetime_difference (datetime_difference) —
    # implemented in _derive as thin wrappers over the SAME pure helpers
    # (parse_datetime, haversine_km), so the trainer's derived features and
    # the prep actions can never disagree about the math. haversine reads
    # four coordinate columns (lat_a, lon_a, lat_b, lon_b); the difference
    # ops read two; everything else reads one.
    # Fix wave 5 (KC9 §gap 1): ``year`` joins the calendar parts — the single
    # biggest feature gap the campaign measured (−0.039 RMSLE on Bike
    # Sharing, 41% of the winner gap; the +64.8% 2011→2012 mean shift the
    # non-stationarity finding reports but the vocabulary could not express).
    operation: Literal[
        "log_abs", "difference", "day_of_week", "lag",
        "hour_of_day", "month", "year", "haversine", "abs_datetime_difference",
        # Fix wave 7 (KC15 §"Fix priorities" item 2, the Rossmann blind): the
        # winners' #1 feature family joins the derived vocabulary — per-entity
        # rolling stats over the most recent ``window`` STRICTLY-EARLIER rows
        # of each entity×group cell. Implemented in _derive as a thin wrapper
        # over the SAME pure helper the prep action speaks
        # (studio.actions.derive.grouped_rolling_values), so trainer-derived
        # features and prep columns can never disagree about the math.
        # columns = [value, entity, *group columns] (2-4); the cell is
        # (entity, *groups) and the causal order is the manifest's time
        # column, exactly like ``lag``.
        "rolling_stat",
    ]
    columns: list[str] = Field(min_length=1, max_length=4)
    # Fix wave 7 (KC15): the rolling window (past observations per cell) and
    # the stat reduced over it. Defaults keep a bare
    # Feature(operation="rolling_stat") meaningful (7-day rolling mean, the
    # Rossmann winners' canonical window family); ignored by every other
    # operation.
    window: int = Field(default=7, ge=1, le=10000)
    stat: Literal["mean", "median", "std", "count"] = "mean"


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Fix wave 3 (KC5 §3.2, the Otto wall): "classification" now accepts 3+
    # observed classes — `_target` maps k>2 labels to a sorted-index encoding
    # and the pool selects by multiclass log loss (LightGBM objective
    # "multiclass" with num_class; the gradient-descent logistic candidate
    # reports "unavailable_multiclass" instead of failing). Two observed
    # classes keep the byte-identical binary path. The task kind is derived
    # from the label count, so the split manifest needs no task hint.
    task: Literal["classification", "regression"]
    features: list[str] = Field(min_length=1)
    derived: list[Feature] = Field(default_factory=list, max_length=12)
    discover: bool = False
    boosting: bool = False
    # Fix wave 3 (KC4 §3.4, both competitions): the inner-selection metric.
    # "auto" keeps today's task defaults (brier / mae — byte-identical) and
    # resolves to logloss for k>2 classification; explicit values override.
    # KC4 WNV measured the default shipping the constant (inner brier 0.0272
    # beat lightgbm's 0.0282 despite lightgbm's inner AUC 0.7015); KC4 HHP
    # measured mae selection shipping the wrong candidate (lightgbm won inner
    # MAE while losing RMSE) — "auc" and "rmse" are the escape metrics.
    # Fix wave 7 adds the two competition metrics the campaign measured as
    # unselectable: "qwk" for k>2 classification (KC13: "no QWK/ordinal
    # metric anywhere — selection_metric offers brier/auc/mae/rmse/logloss
    # only" while Prudential's metric IS QWK) and "rmspe" for regression
    # (KC12: "binary logloss not selectable" on Criteo; Rossmann's metric).
    selection_metric: Literal["auto", "brier", "auc", "mae", "rmse", "logloss", "qwk", "rmspe"] = "auto"
    # Fix wave 3 (KC4 HHP §3.4): the regression boosted candidate's objective.
    # "regression_l1" (default, unchanged) | "regression" (L2) | "tweedie".
    # The fixed-L1 LightGBM predicted ~0 for everyone on the 84.5%-zero
    # DaysInHospital target (−0.054 sealed RMSLE vs its own pool's Ridge);
    # external anchors: LGBM L2-on-log 0.46333 vs the L1 run's 0.51939.
    boosting_objective: Literal["regression_l1", "regression", "tweedie"] = "regression_l1"
    # Tweedie variance power, 1 < p <= 2 (1.5 = compound Poisson-gamma, the
    # JAMIA zero-inflated semi-continuous convention; only used by "tweedie").
    tweedie_variance_power: float = Field(default=1.5, gt=1.0, le=2.0)
    # Fix wave 3 (KC5 §3.7): integer-coded categorical columns the encoder
    # routes to the categorical path are ALSO passed to LightGBM natively
    # (categorical_feature) — measured +0.016 AUC on the real Amazon mirror —
    # instead of one-hot top-16 dummies. False keeps the one-hot treatment
    # for every candidate. Continuous-measured small-int features (age,
    # GMSC's delinquency counts) never route to the categorical path, so
    # this flag cannot move them.
    native_categorical: bool = True
    label_review_limit: int = Field(default=10, ge=0, le=10000)
    unavailable: list[str] = Field(default_factory=list)
    allow_protected: bool = False
    # Features the user confirms exist at prediction time; exempt from the
    # value-based leakage ban AND (fix wave 3, KC5 §3.5) from the
    # identifier-policy domain rules (the check-path what_to_ignore list) —
    # the trainer's intake notes the override; `check`'s exit-2 list is
    # unchanged (KC5: confirmed_features ["MGR_ID"] did not lift the refusal
    # because the hatch was implemented for value screens only).
    confirmed_features: list[str] = Field(default_factory=list)
    sentinels: list[str] = Field(default_factory=list)
    budget_seconds: float = Field(default=10, gt=0, le=3600)
    min_group: int = Field(default=5, ge=5)
    group_report: str | None = None
    intended_use: str = ""
    prediction_time: str = ""
    # Wave 1, Item 3: pre/post calibration evidence required when lineage records
    # a class-resampling action — Brier + calibration slope/intercept for the
    # resampled pipeline vs the un-resampled baseline (the replayable trainer can
    # produce both arms; scores() reports all three numbers per arm).
    resampling_calibration_ab: "ResamplingCalibrationAB | None" = None
    # Wave 2, Item 1 (R1 item 8 / R2 item 11): label-maturity metadata. Fraud
    # labels arrive with chargeback/investigation delay (median 7 days, 15%
    # never; Report 11 F8), so rows near the snapshot's edge carry censored
    # labels — naive training on labels-known-today measured AUC-PR 0.158 vs
    # 0.930 with 14-day-matured labels, the strongest measured leakage story
    # in the corpus. ``maturation_window_days`` declares the domain maturation
    # window; ``label_available_time`` declares a per-row label-arrival
    # timestamp column (the Tecton-style bitemporal axis). Either declaration
    # switches the trainer from flag-only to exclusion: rows whose labels
    # cannot have matured by the snapshot as-of time are excluded from
    # fitting AND from test scoring, with a named finding in the report.
    maturation_window_days: int | None = Field(default=None, ge=1, le=3650)
    label_available_time: str | None = None
    # Fix wave 5 (KC11 §3.5, the TREA finding): what to do with classes too
    # rare to survive any split. KC11 measured the 6-row TREA class killing
    # EVERY temporal split of the 878k SF-Crime mirror through the old
    # "classification requires two training classes and no unseen evaluation
    # label" gate — KC5's gate doing its job on data it was never meant to
    # see. "fail" (the default) keeps that hard gate exactly as it was;
    # "exclude" drops the rows of every class with fewer than
    # ``rare_class_min_rows`` rows across the run's partitions from fitting
    # AND test scoring, with a disclosed report note; "merge" first pools the
    # rare classes into an "__OTHER__" bucket, and a bucket still under the
    # threshold is itself excluded (a 6-row bucket is exactly the 6-row
    # TREA problem again). Best-effort, never a guarantee: a surviving class
    # can still be lost to split geometry — raise the threshold if so.
    rare_class_action: Literal["fail", "exclude", "merge"] = "fail"
    rare_class_min_rows: int = Field(default=10, ge=1)
    # Fix wave 7 (KC13, the Prudential blind; KC14 Prudential): the ordinal
    # decode rule for k>2 targets. KC13 measured ~99% of the Prudential gap
    # living in the DECODE, not the model: the same probabilities scored
    # 0.5734 (argmax) / 0.6165 (round-expected, +0.043 free) / 0.6780
    # (oracle 7-threshold tuning) — "+0.0992 QWK = 78% of the gap" (KC14).
    # "argmax" (default) keeps the historical decode byte-identical;
    # "round_expected" decodes round(sum(i * p_i)) — the zero-parameter
    # ordinal decode; "qwk_optimal" fits k-1 thresholds on the
    # INNER-VALIDATION predictions by greedy coordinate search maximizing
    # QWK (the 1st-place winner's documented method), records them in the
    # artifact, and verify_training_run replays them exactly. Binary
    # classification is unchanged under every rule (argmax == the only
    # decode); regression configs fail loudly (the option is ordinal-only).
    decision_rule: Literal["argmax", "qwk_optimal", "round_expected"] = "argmax"
    # Fix wave 7 (KC14 Allstate / KC15 Rossmann — "the two cheapest large
    # wins"): post-fit metric alignment on the inner-validation predictions.
    # KC14 measured the log-target trick alone worth −36 MAE on Allstate;
    # KC15 measured RMSPE-optimal shrinkage 0.9351 → −0.0116 on Rossmann —
    # free, post-processing gains the trainer had no vocabulary for. The
    # factor is fit on the selected candidate's out-of-sample inner
    # predictions (median-shift for mae, variance scaling for rmse,
    # f* = sum(yhat/y)/sum(yhat^2/y^2) for rmspe — the zero-exclusion
    # convention), recorded in the artifact, applied to the test
    # predictions and replayed exactly by verify_training_run. Default
    # False keeps every existing run byte-identical. Regression-only;
    # classification configs fail loudly.
    metric_alignment: bool = False
    # Fix wave 7 (KC14 Porto): how the boosted candidate reads
    # integer-coded nominal columns. KC14 measured native_categorical=True
    # as a per-dataset trap (Porto: −0.0243 Gini vs one-hot on identical
    # folds; Amazon: +0.016 AUC) — "needs arbitration logic or per-comp
    # probing, not a fixed default." "auto" (the new default) fits BOTH
    # paths on the inner split and selects the better inner metric
    # (deterministic, validation-only; ties -> one-hot), recording which
    # won and why in the report; "native" and "onehot" are the explicit
    # overrides. native_categorical=False keeps its wave-3 meaning (force
    # one-hot, no arbitration).
    categorical_strategy: Literal["auto", "native", "onehot"] = "auto"
    # Fix wave 7 (KC15 §"Fix priorities" item 1, the Rossmann blind): the
    # declared entity/grouping-variable columns. KC15 measured Store
    # (1,115 distinct) riding the matrix as plain numeric — "the per-entity
    # signal that decides the comp is invisible to its typing rules
    # (1000-cap + packed-int rule)" — because the encoder's guards were
    # written for measurements. A declared entity IS a grouping variable,
    # not a measurement: these columns route to the categorical path
    # (native code maps for the boosted candidate) regardless of the
    # 1000-distinct cap, the 5% distinct-share guard and the packed-int
    # rule. They must be training features, or the manifest's group column
    # (declaring the split's group key as an entity opts it INTO the matrix
    # — the only way the protected split keys ever become features).
    entity_columns: list[str] = Field(default_factory=list)


class CalibrationArm(BaseModel):
    """One arm of the resampling calibration A/B (Brier + Cox slope/intercept)."""
    model_config = ConfigDict(extra="forbid")
    brier: float
    calibration_slope: float
    calibration_intercept: float


class ResamplingCalibrationAB(BaseModel):
    """Pre/post calibration comparison attached by the operator after resampling.

    JAMIA 2022 evidence (Elor et al.): resampling damages the calibration
    intercept (<= -4.5 at 1% prevalence) with no AUROC gain, so thresholds fit
    on a resampled pipeline are not trustworthy until this comparison exists.
    """
    model_config = ConfigDict(extra="forbid")
    resampled: CalibrationArm
    unresampled: CalibrationArm


# --- Wave 1 gates: adversarial validation + resampling provenance ---------------
# Item 1: interpretation split for the train-vs-test adversarial AUC, resolved
# empirically over the 48 ablation CLEAN controls (6 seeds x 8 types, the same
# seeded splits train_baseline builds): measured AUCs run 0.32-0.60, median
# 0.47 — 48/48 silent, i.e. 0% above either bar (re-measured and enforced by
# tests/test_wave1_trainer_gates.py). The note bar keeps shift.compare's own
# >=0.7 "SHIFTED" convention (its notes fire there too; measured margin 0.10);
# the entity bar follows the IEEE-CIS 1st-place reading: adversarial AUC ~ 1
# is entity/population shift (client turnover), not concept drift (measured
# margin 0.35). The panel's ~0.8 suggestion sits inside the drift band and
# would only thin the informational notes, so the lower convention wins.
_ADVERSARIAL_NOTE_AUC = 0.7
_ADVERSARIAL_ENTITY_SHIFT_AUC = 0.95
_ADVERSARIAL_MAX_ROWS = 10_000  # deterministic stride sample; bounds the screen's model cost

# Item 3: lineage action tokens that record class resampling. Provenance-based
# by design (SMOTE interpolates, so duplicate/row screens cannot see it), and
# class-WEIGHT training never matches: it is not resampling (JAMIA 2022).
# Deliberately explicit class-rebalancing vocabulary: plain subsampling
# (``sample_rows``) takes a subset rather than rebalancing classes, and a bare
# ``resampl`` token is NOT matched because time-grid resampling is a legitimate
# non-rebalancing step in series pipelines.
_RESAMPLING_ACTION_TOKENS = ("smote", "adasyn", "oversampl", "undersampl", "upsampl",
                             "downsampl", "rebalanc", "class_balanc", "augment_minor")


#: Direct dependencies whose versions shape numeric behavior; recorded in every
#: training report so a replay under a different environment can warn.
_DEPENDENCIES = ("duckdb", "lightgbm", "numpy", "pandas", "scikit-learn")


def _dependency_versions() -> dict[str, str]:
    """Installed direct-dependency versions (present ones only, sorted keys).

    ``importlib.metadata`` reads the installed distributions directly — no
    subprocess calls into pip, deterministic within one environment. Optional
    extras (pandas/duckdb/scikit-learn/lightgbm) appear only when installed,
    so the stamp stays valid for the minimal stdlib+numpy environment.
    """
    from importlib.metadata import PackageNotFoundError, version

    stamp: dict[str, str] = {}
    for name in _DEPENDENCIES:
        try:
            stamp[name] = version(name)
        except PackageNotFoundError:
            continue
    return dict(sorted(stamp.items()))


def _derive(rows, manifest, specs):
    if not specs:
        return rows
    output = [dict(row) for row in rows]
    for spec in specs:
        column = spec.columns[0]
        if spec.operation == "lag":
            if not manifest.time_column:
                raise ValueError("lag requires a chronological manifest")
            entities = defaultdict(list)
            for index, row in enumerate(rows):
                time_value = _timestamp(row[manifest.time_column])
                group = row[manifest.group_column] if manifest.group_column else ""
                entities[group].append((time_value, index))
            for series in entities.values():
                previous = None
                for _, simultaneous in groupby(sorted(series), key=lambda item: item[0]):
                    positions = [index for _, index in simultaneous]
                    for index in positions:
                        output[index][spec.name] = previous
                    # Simultaneous events cannot predict one another.
                    usable = [parsed for index in positions if (parsed := parse_dirty_numeric(rows[index].get(column))) is not None]
                    if usable:
                        previous = float(np.median(usable))
            continue
        if spec.operation == "rolling_stat":
            # Fix wave 7 (KC15, the Rossmann blind): the winners' #1 feature
            # family — per-entity rolling stats inside entity×group cells,
            # strictly causal over the manifest's time axis. A thin wrapper
            # over the SAME pure helper the prep action speaks, so the
            # trainer's derived features and prep columns are the same
            # numbers by construction. columns = [value, entity, *groups].
            if not manifest.time_column:
                raise ValueError("rolling_stat requires a chronological manifest")
            reduced = grouped_rolling_values(
                rows,
                entity_column=spec.columns[1],
                group_columns=spec.columns[2:],
                value_column=column,
                order_column=manifest.time_column,
                window=spec.window,
                stats=[spec.stat],
            )
            for row, values in zip(output, reduced):
                row[spec.name] = values[spec.stat]
            continue
        for source, row in zip(rows, output):
            first = parse_dirty_numeric(source.get(column))
            if spec.operation == "day_of_week":
                raw = source.get(column)
                try:
                    value = int((_timestamp(raw) // 86400 + 3) % 7) if raw else None
                except ValueError:
                    value = None
            elif spec.operation == "difference":
                second = parse_dirty_numeric(source.get(spec.columns[1]))
                value = first - second if first is not None and second is not None else None
            elif spec.operation == "hour_of_day":
                # Fix wave 4 (R11 §4.3): datetime-part ops parse cells with the
                # shared action-layer parser — the exact one datetime_parts
                # uses — so trainer-derived parts and prep-action parts are
                # the same numbers by construction (unparseable -> None).
                stamp = parse_datetime(source.get(column))
                value = stamp.hour if stamp is not None else None
            elif spec.operation == "month":
                stamp = parse_datetime(source.get(column))
                value = stamp.month if stamp is not None else None
            elif spec.operation == "year":
                # Fix wave 5 (KC9 §gap 1): the year calendar part, same shared
                # parser as the other datetime-part ops (and derive.py's
                # datetime_parts) — one vocabulary, one math.
                stamp = parse_datetime(source.get(column))
                value = stamp.year if stamp is not None else None
            elif spec.operation == "abs_datetime_difference":
                start = parse_datetime(source.get(column))
                end = parse_datetime(source.get(spec.columns[1]))
                value = (
                    abs((end - start).total_seconds())
                    if start is not None and end is not None
                    else None
                )
            elif spec.operation == "haversine":
                coordinates = [parse_dirty_numeric(source.get(name)) for name in spec.columns]
                value = haversine_km(*coordinates) if None not in coordinates else None
            else:
                value = math.log1p(abs(first)) if first is not None else None
            row[spec.name] = value if value is not None and math.isfinite(value) else None
    return output


# Competition fix wave 3 (KC5 §3.7, Amazon Employee Access): the encoder's
# categorical path fired only when fewer than 85% of observed values parsed
# as numbers, so all nine integer-coded ROLE_* columns took the numeric
# scale/center/clip path — "the 16-category cap never fires" — while
# native-categorical LightGBM was measured worth +0.016 AUC on the real
# 32,769-row mirror. The heuristic below routes integer-coded NOMINAL
# columns to the categorical path and is deliberately conservative so
# measured continuous small-int features stay numeric (KC2: GMSC's
# delinquency counts and age carry the tool logistic's pinned 0.65040 raw /
# 0.80553 cleaned validation AUC and must not move).
_INT_CATEGORY_MAX_DISTINCT = 1000
_INT_CATEGORY_DISTINCT_SHARE = 0.05


def _integer_nominal_codes(numbers, observed_count, *, entity=False):
    """Code map for an integer-coded nominal column, or None to stay numeric.

    A column routes to the categorical path only when EVERY observed value is
    an integer AND the guards hold:

    1. 2 <= distinct count <= ``_INT_CATEGORY_MAX_DISTINCT`` — entity-scale
       keys (Amazon's RESOURCE at 7,518 distinct, MGR_ID at 4,243) stay
       numeric; KC5's GROUP run measured +0.14 AUC of pure row memorization
       on MGR_ID, so the trainer does not hand bigger keys a native split
       vocabulary.
    2. distinct count < 5% of observed rows — per-row-ish integer values
       (dates as ordinals, small fixtures) stay numeric.
    3. the distinct values are NOT packed on their integer scale: a count or
       ordinal measurement scale (age, NumberOfTime30-59DaysPastDueNotWorse)
       has at least half of its consecutive distinct-value gaps equal to 1
       even when the 96/98 sentinel family pads the top, while arbitrary
       code scales (Amazon's 117961-style 6-digit ROLE_* codes) have large
       gaps everywhere.

    Fix wave 7 (KC15): ``entity=True`` — a DECLARED entity/grouping column —
    skips all three guards. KC15 measured Rossmann's Store (1,115 distinct,
    packed 1..1115 integers) riding the matrix as plain numeric because the
    1000-cap AND the packed-int rule both fired: "the per-entity signal that
    decides the comp is invisible to its typing rules." An entity IS a
    grouping variable, not a measurement — the guards exist to protect
    measured scales, and none of them describes an entity key. The
    all-integer check stays (a non-integral entity column is a measured
    scale, whatever its cardinality) as does the constant check (a
    single-distinct column is a constant, not a vocabulary).

    Returns ``{"codes": {value_key: code}, "missing_code": n}`` with codes
    keyed by the canonical integer string (JSON-stable, replay-safe), or
    None when the column stays numeric.
    """
    distinct = sorted(set(numbers))
    if len(distinct) < 2 or any(value != int(value) for value in distinct):
        return None
    if not entity:
        if len(distinct) > _INT_CATEGORY_MAX_DISTINCT:
            return None
        if len(distinct) >= observed_count * _INT_CATEGORY_DISTINCT_SHARE:
            return None
        gaps = [later - earlier for earlier, later in zip(distinct, distinct[1:])]
        if float(np.median(gaps)) <= 1.0:
            return None  # packed ordinal/count scale: values carry magnitude meaning
    return {"codes": {str(int(value)): code for code, value in enumerate(distinct)},
            "missing_code": len(distinct)}


def _fit_encoder(rows, columns, sentinels, entities=frozenset()):
    encoded = {}
    for column in columns:
        observed = [row[column] for row in rows if cell_status(row.get(column), numeric=False, sentinels=sentinels) == "observed"]
        numbers = [val for value in observed if (val := parse_dirty_numeric(value)) is not None]
        if not observed:
            encoded[column] = {"kind": "unresolved"}
        elif len(numbers) >= len(observed) * .85:
            # Fix wave 7 (KC15): a DECLARED entity column routes to the
            # categorical path regardless of the measurement-scale guards —
            # the entity IS a grouping variable, not a measurement.
            codes = (_integer_nominal_codes(numbers, len(observed), entity=column in entities)
                     if len(numbers) == len(observed) else None)
            if codes is not None:
                # Integer-coded nominal (KC5 §3.7): keep the existing one-hot
                # top-16 treatment for the non-boosted candidates and record
                # the code map for the native-categorical boosted candidate.
                counts = Counter(str(value) for value in observed)
                categories = sorted(counts, key=lambda value: (-counts[value], value))[:16]
                encoded[column] = {"kind": "categorical", "categories": categories,
                                  "fill": categories[0], **codes}
            else:
                scale = max(1., max(abs(value) for value in numbers))
                scaled = np.array(numbers) / scale
                encoded[column] = {"kind": "numeric", "scale": scale, "fill": float(np.median(scaled)),
                                   "center": float(np.mean(scaled)), "spread": max(float(np.std(scaled)), 1e-12)}
        else:
            counts = Counter(str(value) for value in observed)
            categories = sorted(counts, key=lambda value: (-counts[value], value))[:16]
            encoded[column] = {"kind": "categorical", "categories": categories, "fill": categories[0]}
    return encoded


def _categorical_plan(encoder, native):
    """Per-column emission plan shared by the matrix width and column-index walks."""
    plan = []
    for column, info in encoder.items():
        kind = info["kind"]
        if kind == "numeric":
            plan.append((column, info, False))
        elif kind == "categorical":
            plan.append((column, info, native and "codes" in info))
        else:
            plan.append((column, info, None))
    return plan


def _categorical_feature(encoder, native=False):
    """Matrix column indices (0-based, past the leading intercept) of native code columns."""
    indices, offset = [], 1
    for _, info, code_mode in _categorical_plan(encoder, native):
        if info["kind"] == "numeric":
            offset += 2
        elif info["kind"] == "categorical":
            if code_mode:
                indices.append(offset)
                offset += 2
            else:
                offset += 1 + len(info["categories"])
        else:
            offset += 1
    return indices


def _matrix_width(encoder, native):
    """Design-matrix width under the emission plan (fix wave 7, KC12/KC14:
    the refit budget scales on the exact cell count the matrix will cost)."""
    return 1 + sum(2 if info["kind"] == "numeric" else
                   (2 if code_mode else 1 + len(info["categories"])) if info["kind"] == "categorical"
                   else 1
                   for _, info, code_mode in _categorical_plan(encoder, native))


def _matrix(rows, encoder, sentinels, *, native=False):
    if not rows:
        raise ValueError("a training or evaluation partition is empty")
    plan = _categorical_plan(encoder, native)
    matrix = np.empty((len(rows), _matrix_width(encoder, native)), dtype=float)
    for index, row in enumerate(rows):
        vector = [1.]
        for column, info, code_mode in plan:
            value = row.get(column)
            kind = info["kind"]
            missing = cell_status(value, numeric=False, sentinels=sentinels) != "observed"
            flag = missing
            if kind == "numeric":
                parsed = None if missing else parse_dirty_numeric(value)
                if parsed is None:
                    flag = True
                x = info["fill"] if parsed is None else parsed / info["scale"]
                vector.append(min(max((x - info["center"]) / info["spread"], -20.), 20.))
            elif kind == "categorical":
                if code_mode:
                    # Native code column (KC5 §3.7): raw non-negative code,
                    # never scaled/centred/clipped — LightGBM's categorical
                    # split needs the integer codes intact. Blank, sentinel,
                    # unparseable and unseen values all fall to missing_code
                    # (the one-hot path's all-zero dummies analogue); only
                    # the genuinely missing/unparseable ones raise the flag.
                    parsed = None if missing else parse_dirty_numeric(value)
                    code = info["missing_code"]
                    if parsed is None:
                        flag = True
                    elif parsed == int(parsed):
                        code = info["codes"].get(str(int(parsed)), info["missing_code"])
                    vector.append(float(code))
                else:
                    x = info["fill"] if missing else str(value)
                    vector.extend(float(x == category) for category in info["categories"])
            vector.append(float(flag))
        matrix[index] = vector
    return matrix


def _target(rows, target, task, labels=None):
    values = [row.get(target) for row in rows]
    if any(value is None or str(value).strip() == "" for value in values):
        raise ValueError("train/validation/test require observed target values")
    if task == "regression":
        parsed = [parse_dirty_numeric(value) for value in values]
        if any(value is None for value in parsed):
            raise ValueError("regression requires finite numeric targets")
        return np.array(parsed, dtype=float), []
    encoded = [str(value) for value in values]
    labels = labels if labels is not None else sorted(set(encoded))
    if len(labels) < 2 or not set(encoded).issubset(labels):
        raise ValueError("classification requires two training classes and no unseen evaluation label")
    if len(labels) == 2:
        # The binary path is byte-identical to the pre-multiclass trainer.
        return np.array([value == labels[1] for value in encoded], dtype=float), labels
    # Fix wave 3 (KC5 §3.2): k>2 observed classes map to their sorted-index
    # encoding (0..k-1 over the sorted label list) — the Otto 9-class target
    # trains instead of dying at the old "requires two training classes" wall.
    index = {label: position for position, label in enumerate(labels)}
    return np.array([index[value] for value in encoded], dtype=np.int64), labels


def _predict(matrix, model):
    if model["kind"] == "lightgbm":
        import lightgbm as lgb

        return lgb.Booster(model_str=model["text"]).predict(matrix, num_threads=1)
    values = matrix @ np.array(model["weights"])
    if model["kind"] == "logistic":
        return 1 / (1 + np.exp(-np.clip(values, -35, 35)))
    return values * model["scale"]


def _fit(matrix, values, kind, deadline):
    weights = np.zeros(matrix.shape[1])
    scale = 1. if kind == "logistic" else max(1., float(np.max(np.abs(values))))
    model = {"kind": kind, "scale": scale, "weights": []}
    step = min(.25, 1 / max(1., float(np.sum(matrix * matrix)) / len(matrix)))
    for _ in range(160):
        if time.monotonic() >= deadline:
            raise TimeoutError("candidate exceeded the training budget")
        model["weights"] = weights
        gradient = (matrix.T @ ((_predict(matrix, model) - values) / scale)) / len(matrix)
        gradient[1:] += .015 * weights[1:]
        weights -= step * gradient
    model["weights"] = weights.tolist()
    return model


def _boosting_params(config, labels):
    """LightGBM objective parameters for the boosted candidate (fixes 1 + 4).

    Regression follows ``config.boosting_objective`` (KC4 HHP §3.4: the fixed
    L1 predicts ~0 on an 84.5%-zero target; L2-on-log anchored 0.46333 RMSLE
    externally). Classification keeps the binary objective unless k>2 labels
    are observed, when the multiclass softmax objective carries num_class
    (KC5 §3.2: LightGBM 4.6 supports it natively — the ungoverned histogram
    path already proves it). Misconfiguration fails loudly BEFORE any fit.

    Fix wave 5 (KC11 §3.5, the divergence ladder): the k>2 objective also
    carries ``max_delta_step=0.9``. On the 878k-row 39-class SF-Crime mirror
    the trainer's own LightGBM (31 leaves, lr .05, 120 rounds) DIVERGED —
    train loss rose 2.73 -> 3.75 (40 rounds) -> 13.34 (120 rounds), inner
    logloss 13.72 vs the class-prior's 2.66, so the governed pool shipped
    the prior at sealed 2.68190. The top-ranker kernel's own one config line
    converts the same fit to inner 2.484 / sealed 2.43354 = top-19% of the
    captured leaderboard — "the floor is exactly one max_delta_step away
    from knee-deep water." The binary and regression objectives keep their
    byte-identical parameter sets.
    """
    if config.task == "regression":
        if config.boosting_objective == "tweedie":
            return {"objective": "tweedie", "variance_power": config.tweedie_variance_power}
        return {"objective": config.boosting_objective}
    if config.boosting_objective != "regression_l1":
        raise ValueError(
            f"boosting_objective {config.boosting_objective!r} is a regression-pool option; "
            "classification candidates keep their own binary/multiclass objectives"
        )
    if labels is not None and len(labels) > 2:
        return {"objective": "multiclass", "num_class": len(labels), "max_delta_step": 0.9}
    return {"objective": "binary"}


def _fit_boosting(matrix, values, task, seed, deadline, *, objective=None, num_class=None,
                  variance_power=None, max_delta_step=None, categorical_feature=(),
                  rounds=120, leaves=31):
    import lightgbm as lgb

    def check_budget(_):
        if time.monotonic() >= deadline:
            raise TimeoutError("LightGBM exceeded the training budget")

    check_budget.before_iteration = True
    check_budget(None)
    params = {
        "objective": objective or ("binary" if task == "classification" else "regression_l1"),
        "seed": seed % (2**31 - 1),
        "deterministic": True, "force_col_wise": True, "num_threads": 1,
        "verbosity": -1, "num_leaves": leaves, "learning_rate": .05,
    }
    if num_class is not None:
        params["num_class"] = num_class
    if variance_power is not None:
        params["variance_power"] = variance_power
    if max_delta_step is not None:
        # Fix wave 5 (KC11 §3.5): the multiclass stability clamp — the only
        # new parameter the k>2 objective carries.
        params["max_delta_step"] = max_delta_step
    dataset = (lgb.Dataset(matrix, label=values, categorical_feature=list(categorical_feature))
               if categorical_feature else lgb.Dataset(matrix, label=values))
    booster = lgb.train(
        params,
        dataset,
        # Fix wave 7 (KC14 CTP / KC12): the candidate fits keep the pinned
        # 120 rounds; the FINAL REFIT may run budget-scaled (fewer rounds,
        # fewer leaves) when the data size makes the full-parameter refit
        # structurally unrunnable inside the remaining budget.
        num_boost_round=rounds,
        callbacks=[check_budget],
    )
    check_budget(None)
    model = {"kind": "lightgbm", "version": lgb.__version__, "text": booster.model_to_string()}
    if categorical_feature:
        # The native-categorical stamp (KC5 §3.7): replay and monitor rebuild
        # the code-column matrix from this marker, and verify_training_run's
        # artifact equality binds it.
        model["categorical"] = [int(column) for column in categorical_feature]
    return model


# Competition fix wave 1 (KC1 Ames reality check): the default regression pool's
# regularized linear candidate. KC1 measured the pool's fatal gap — the fixed
# 160-iteration gradient-descent candidate cannot fit a log-transformed
# monetary target (validation MAE 0.41279 vs the naive constant's 0.32268 on
# log(SalePrice)), so the pool fell back to the constant and the default
# configuration scored 0.4242 log-RMSE — at NAIVE level — where KC1's own
# sklearn anchor scored 0.14847 on the identical split ("the single most
# damning number in this report"). Solver choice is measured, not aesthetic:
# on KC1's exact sealed split with THIS trainer's own encoding (top-16 one-hot,
# missing indicators, +-20 clip), RidgeCV scored 0.17649 log-RMSE while LassoCV
# scored 0.21417 — and LassoCV would also WIN the pool's inner MAE selection,
# shipping the worse sealed score — so Ridge is the candidate and Lasso stays
# out. RidgeCV(cv=None) selects alpha by efficient leave-one-out GCV over a
# fixed logspace grid: no RNG anywhere, closed-form SVD arithmetic, so a
# replay refits byte-identical weights (verify_training_run) and the
# scikit-learn version rides the run's existing dependency receipt.
_RIDGE_ALPHAS = tuple(round(float(alpha), 10) for alpha in np.logspace(-4, 4, 33))


def _fit_ridge_cv(matrix, values, deadline):
    """Deterministic RidgeCV fit for the regression pool (competition fix wave 1).

    The intercept folds into weights[0] (the matrix's constant leading
    column), so :func:`_predict`'s plain ``matrix @ weights`` path replays the
    candidate with no special case. ``sklearn`` is an optional dependency of
    the trainer's minimal environment: the candidate catches its absence at
    the pool level and records status "unavailable", leaving the numpy-only
    gradient-descent candidate to carry the pool (and the sklearn version is
    stamped in the run's dependency receipt when present).
    """
    import sklearn
    from sklearn.linear_model import RidgeCV

    if time.monotonic() >= deadline:
        raise TimeoutError("candidate exceeded the training budget")
    fitted = RidgeCV(alphas=list(_RIDGE_ALPHAS)).fit(matrix, values)
    if time.monotonic() >= deadline:
        raise TimeoutError("candidate exceeded the training budget")
    # The matrix carries a constant leading column (1.0), which sklearn
    # centers to zero — its coefficient is exactly 0 and the learned
    # intercept IS the constant term. Folding intercept + coef_[0] into
    # weights[0] keeps every prediction path on the plain matrix @ weights
    # replay of _predict with no special case, byte-identical.
    return {"kind": "linear_cv", "version": sklearn.__version__, "scale": 1.0,
            "weights": [float(fitted.intercept_ + fitted.coef_[0]),
                        *(float(weight) for weight in fitted.coef_[1:])]}


# --- Fix wave 7 (KC13/KC14 Prudential): the ordinal decode ----------------------
#
# KC13 measured ~99% of the Prudential gap in the DECODE, not the model:
# the tool's own probabilities scored 0.5734 argmax / 0.6165 round-expected
# / 0.6780 with oracle 7-threshold tuning, and KC14 priced the same trick at
# "+0.0992 QWK = 78% of the gap" — "QWK-optimal thresholds on the tool's own
# probabilities: 0.65166 = 95.9% depth". The 1st-place winner's documented
# method is exactly this: cutoff optimization on the expected response.

#: Candidate positions for the greedy coordinate search, capped so the search
#: stays deterministic-cost-bounded on large validation sets (stride over the
#: sorted distinct midpoints — the only positions where a decode can change).
_QWK_GRID_CAP = 129
#: Coordinate-search passes over the k-1 thresholds (early exit when stable).
_QWK_SEARCH_PASSES = 3


def _quadratic_weighted_kappa(values, decoded, k):
    """Quadratic weighted kappa between integer class codes (0..k-1).

    QWK = 1 - sum(w * O) / sum(w * E) with w_ij = (i-j)^2 / (k-1)^2, O the
    observed confusion histogram and E its outer-product expectation. The
    Prudential/Krakower metric. None when the denominator degenerates (a
    constant-vs-constant confusion carries no agreement information).
    """
    values = np.asarray(values).astype(np.int64)
    decoded = np.asarray(decoded).astype(np.int64)
    if not len(values):
        return None
    observed = np.bincount(values * k + decoded, minlength=k * k).reshape(k, k).astype(float)
    weights = (np.arange(k)[:, None] - np.arange(k)[None, :]) ** 2 / max(1.0, (k - 1) ** 2)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / len(values)
    denominator = float((weights * expected).sum())
    if denominator <= 0.0:
        return None
    return 1.0 - float((weights * observed).sum()) / denominator


def _decode_probabilities(probabilities, rule, thresholds):
    """Ordinal decode of a (n, k) probability matrix -> integer class codes.

    Both non-argmax rules read the expected response E = sum(i * p_i):
    "round_expected" rounds E (banker's rounding at exact halves, a
    measure-zero boundary); "qwk_optimal" counts how many of the k-1 fitted
    thresholds are <= E (class = #{t_j <= E}), the cumulative-cutoff
    formulation the Prudential winner optimized (KC13: "+0.0992 QWK = 78%
    of the gap").
    """
    probabilities = np.asarray(probabilities, dtype=float)
    k = probabilities.shape[1]
    expected = probabilities @ np.arange(k, dtype=float)
    if rule == "round_expected":
        return np.clip(np.rint(expected), 0, k - 1).astype(np.int64)
    if rule == "qwk_optimal":
        ordered = np.asarray(thresholds, dtype=float)
        return np.searchsorted(ordered, expected, side="right").astype(np.int64)
    raise ValueError(f"unknown decision rule {rule!r}")


def _fit_qwk_thresholds(probabilities, values, k):
    """k-1 QWK-optimal decode thresholds by greedy coordinate search.

    Fit on the INNER-VALIDATION predictions only (out-of-sample — the same
    rows the pool's selection metric reads), the 1st-place winner's
    documented method (KC13: the same probabilities argmax-decode to 0.5734
    but carry 0.67797 with tuned cutoffs). Candidates are the midpoints
    between consecutive distinct expected values (stride-capped for cost);
    the incumbent starts at the k-1 equal-frequency quantiles of E (every
    class starts with decode membership); each coordinate is swept in order
    within its neighbours' bounds; strictly-better wins, ties keep the
    earlier candidate; the search stops after a pass with no improvement.
    Fully deterministic.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    values = np.asarray(values).astype(np.int64)
    expected = probabilities @ np.arange(k, dtype=float)
    if k < 2:
        return []
    unique = np.unique(expected)
    if len(unique) < 2:
        # A constant expected response (the prior's degenerate case): every
        # threshold position decodes identically; keep the quantile incumbent.
        return [float(np.quantile(expected, (position + 1) / k)) for position in range(k - 1)]
    grid = (unique[:-1] + unique[1:]) / 2
    if len(grid) > _QWK_GRID_CAP:
        grid = grid[np.linspace(0, len(grid) - 1, _QWK_GRID_CAP).astype(int)]
    thresholds = np.quantile(expected, [(position + 1) / k for position in range(k - 1)])
    best = _quadratic_weighted_kappa(
        values, np.searchsorted(thresholds, expected, side="right"), k)
    for _ in range(_QWK_SEARCH_PASSES):
        improved = False
        for position in range(k - 1):
            lower = thresholds[position - 1] if position else -np.inf
            upper = thresholds[position + 1] if position + 1 < k - 1 else np.inf
            for candidate in grid:
                if not lower <= candidate <= upper:
                    continue
                trial = thresholds.copy()
                trial[position] = candidate
                score = _quadratic_weighted_kappa(
                    values, np.searchsorted(trial, expected, side="right"), k)
                if score is not None and (best is None or score > best):
                    thresholds, best, improved = trial, score, True
        if not improved:
            break
    return [float(threshold) for threshold in thresholds]


def _multiclass_scores(values, predictions, decoded=None):
    """Deterministic multiclass scores (fix wave 3, KC5 §3.2).

    ``values`` are sorted-index class codes; ``predictions`` the (n, k)
    probability matrix. Log loss is the selection metric (the Otto metric);
    the per-class one-vs-rest Brier summary (aligned with the sorted label
    list in the report's ``classes``) is the calibration reporting — kept
    simple and deterministic, no resampling, no per-class refits.

    Fix wave 7 (KC13/KC14): ``qwk`` — the quadratic weighted kappa of the
    decoded classes — joins the score set, decoded by argmax unless
    ``decoded`` codes are supplied (the decision-rule decode of fixes 1:
    KC13 measured argmax costing ~0.10 QWK vs the tuned cutoffs on the same
    probabilities; the key makes that gap visible in every report).
    """
    values = np.asarray(values).astype(np.int64)
    predictions = np.asarray(predictions, dtype=float)
    support = np.bincount(values, minlength=predictions.shape[1])
    onehot = np.eye(predictions.shape[1], dtype=float)[values]
    picked = np.clip(predictions[np.arange(len(values)), values], 1e-12, None)
    briers = [float(np.mean((onehot[:, index] - predictions[:, index]) ** 2))
              for index in range(predictions.shape[1])]
    # Fix wave 7 (KC13/KC14 Prudential): the decode under score — argmax
    # (the historical default) or the decision-rule codes.
    codes = (predictions.argmax(axis=1) if decoded is None
             else np.asarray(decoded).astype(np.int64))
    return {
        "logloss": float(-np.mean(np.log(picked))),
        "accuracy": float(np.mean(codes == values)),
        "qwk": _quadratic_weighted_kappa(values, codes, predictions.shape[1]),
        "brier_macro": float(np.mean(briers)),
        "per_class_brier": briers,
        "class_support": [int(count) for count in support],
    }


# Fix wave 3 (KC4 §3.4): which selection metrics improve upward. Brier, MAE,
# RMSE and multiclass log loss are losses (lower wins — the trainer's
# historical comparison); AUC is a discrimination gain and must select the
# HIGHER inner-validation score (KC4 WNV: lightgbm's inner AUC 0.7015 vs
# the constant's 0.5 — the metric-blind comparison would have kept the
# constant, which is exactly the bug the option exists to fix).
# Fix wave 7 (KC13): QWK is a higher-is-better agreement score too —
# Prudential's competition metric, now selectable.
_SELECTION_HIGHER_IS_BETTER = frozenset({"auc", "qwk"})


def _selection_improves(candidate_score, incumbent_score, metric):
    """Does ``candidate_score`` beat ``incumbent_score`` under the metric's
    direction? (None scores never win; a None incumbent always loses — the
    pool's existing ``best is None or improves`` comparison, extracted so the
    wave-7 categorical arbitration and metric-alignment stages read the
    same rule the pool does.)"""
    if candidate_score is None:
        return False
    if incumbent_score is None:
        return True
    return (candidate_score > incumbent_score if metric in _SELECTION_HIGHER_IS_BETTER
            else candidate_score < incumbent_score)


def _resolve_selection_metric(config, labels):
    """The inner-selection metric, validated loudly (fix wave 3, KC4 §3.4).

    "auto" keeps the task default (brier / mae / logloss for k>2) so the
    default path stays byte-identical; explicit choices must fit the task
    and label count. KC4 measured the cost of the fixed defaults — WNV:
    brier selection shipped the constant while lightgbm's inner AUC was
    0.7015; HHP: mae selection shipped the candidate that lost RMSE.

    Fix wave 7 (KC13/KC12): "qwk" joins the k>2 choices (KC13: "no
    QWK/ordinal metric anywhere" while Prudential's metric IS QWK) and
    "rmspe" the regression choices (KC12: Rossmann/Criteo-style relative
    metrics were unselectable).
    """
    if config.task == "regression":
        default, allowed = "mae", ("mae", "rmse", "rmspe")
    elif labels is not None and len(labels) > 2:
        default, allowed = "logloss", ("logloss", "qwk")
    else:
        default, allowed = "brier", ("brier", "auc")
    if config.selection_metric == "auto":
        return default
    if config.selection_metric not in allowed:
        raise ValueError(
            f"selection_metric {config.selection_metric!r} is not available for this task "
            f"(allowed: {', '.join(allowed)}; KC4: brier selection shipped WNV's constant despite "
            f"lightgbm's inner AUC 0.7015, and mae selection shipped HHP's wrong candidate — "
            f"pick the metric the competition actually scores)"
        )
    return config.selection_metric


def scores(values, predictions, task, *, decoded=None):
    values = np.asarray(values)
    predictions = np.asarray(predictions)
    if task == "multiclass" or (task == "classification" and predictions.ndim == 2):
        # k>2 classification (fix wave 3): the trainer passes "multiclass"
        # explicitly; the ndim fallback keeps external callers (monitor,
        # notebook) correct when they hand the recorded config task through.
        return _multiclass_scores(values, predictions, decoded)
    values = values.astype(float)
    if task == "regression":
        errors = np.abs(values - predictions)
        # Fix wave 7 (KC12/KC15): rmspe joins the regression score set —
        # Rossmann's metric, zero-exclusion convention (KC15: TS_GATE_04
        # matched the RMSPE zero-exclusion convention), None when no row has
        # a nonzero target. Additive key: recorded metrics still replay.
        nonzero = values != 0
        rmspe = (float(np.sqrt(np.mean(((values[nonzero] - predictions[nonzero]) / values[nonzero]) ** 2)))
                if nonzero.any() else None)
        return {"mae": float(np.mean(errors)), "rmse": float(np.sqrt(np.mean(errors ** 2))),
                "rmspe": rmspe}
    probabilities = np.clip(predictions, 1e-12, 1 - 1e-12)
    bins = np.minimum((probabilities*10).astype(int), 9)
    ece = sum(
        float(np.mean(mask) * abs(np.mean(probabilities[mask]) - np.mean(values[mask])))
        for index in range(10) if np.any(mask := bins == index)
    )
    result = {
        "brier": float(np.mean((values - probabilities)**2)),
        "accuracy": float(np.mean((probabilities >= .5) == values)),
        "prevalence": float(np.mean(values)), "ece": ece,
    }
    positives = values == 1
    if 0 < positives.sum() < len(values):
        # Tie-aware Mann-Whitney AUC; KS from the class-conditional score CDFs.
        unique, inverse, counts = np.unique(probabilities, return_inverse=True, return_counts=True)
        average_rank = np.cumsum(counts) - (counts - 1) / 2
        n_pos, n_neg = int(positives.sum()), int((~positives).sum())
        auc = float((average_rank[inverse][positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
        cdf_pos = np.cumsum(np.bincount(inverse[positives], minlength=len(unique))) / n_pos
        cdf_neg = np.cumsum(np.bincount(inverse[~positives], minlength=len(unique))) / n_neg
        # PR-AUC (average precision): stepwise precision sums over the distinct
        # score thresholds, descending — Saito & Rehmsmeier (2015). AUROC is
        # invariant to a prevalence change with identical class-conditional
        # score distributions, PR-AUC is not (its random baseline IS the
        # prevalence, co-reported above), so both are reported. With fewer
        # than 20 positives the estimate is unstable and is flagged as such.
        order = np.argsort(-probabilities, kind="stable")
        ordered_scores = probabilities[order]
        ordered_labels = values[order]
        threshold_end = np.append(ordered_scores[1:] != ordered_scores[:-1], True)
        tp_cumulative = np.cumsum(ordered_labels)
        positions = np.arange(1, len(values) + 1)
        precisions = tp_cumulative[threshold_end] / positions[threshold_end]
        recalls = tp_cumulative[threshold_end] / n_pos
        pr_auc = float(np.sum(np.diff(np.append(0.0, recalls)) * precisions))
        result.update(auc=auc, gini=2 * auc - 1, ks=float(np.max(np.abs(cdf_pos - cdf_neg))),
                      pr_auc=pr_auc, pr_auc_unstable=n_pos < 20)
    # Cox calibration slope/intercept: logistic recalibration of the outcome on
    # the logit of the prediction (slope 1, intercept 0 = calibrated). Resampling
    # damages the intercept with no AUROC gain (<= -4.5 at 1% prevalence; Elor
    # 2022, JAMIA; van den Goorbergh 2022), so the resampling provenance gate
    # below requires exactly these numbers per arm before thresholds are
    # trusted. A few Newton steps, pure numpy, deterministic; degenerate fits
    # (perfect separation) report None instead of a diverged number.
    logits = np.log(probabilities / (1 - probabilities))
    if len(np.unique(logits)) == 1:
        # Constant prediction (the naive baseline): only the intercept is
        # identifiable — the mean-calibration correction — and the slope stays
        # at the neutral 1 by construction.
        observed = float(np.mean(values)) if len(values) else 0.0
        if 0.0 < observed < 1.0:
            slope, intercept = 1.0, math.log(observed / (1 - observed)) - float(logits[0])
        else:
            slope = intercept = None
    else:
        slope, intercept = 1.0, 0.0
        for _ in range(25):
            eta = np.clip(intercept + slope * logits, -35, 35)
            p = 1 / (1 + np.exp(-eta))
            weight = np.clip(p * (1 - p), 1e-6, None)
            gradient = np.array([np.sum(values - p), np.sum((values - p) * logits)])
            hessian = np.array([[np.sum(weight), np.sum(weight * logits)],
                                [np.sum(weight * logits), np.sum(weight * logits * logits)]])
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            intercept, slope = intercept + step[0], slope + step[1]
            if not (np.isfinite(intercept) and np.isfinite(slope)) or float(np.max(np.abs(step))) < 1e-10:
                break
        if not (np.isfinite(slope) and np.isfinite(intercept)):
            slope = intercept = None
    result["calibration_slope"] = None if slope is None else float(slope)
    result["calibration_intercept"] = None if intercept is None else float(intercept)
    return result


# --- Fix wave 7 (KC14 Allstate / KC15 Rossmann): post-fit metric alignment ------

def _fit_metric_alignment(valid_predictions, y_valid, metric):
    """Metric-optimal post-fit alignment fit on the INNER-VALIDATION
    predictions (fix wave 7, KC14/KC15 — "the two cheapest large wins").

    One closed-form parameter per selection metric, each the minimizer of
    that metric over a scalar correction of the predictions:

    * mae — median shift: c* = median(y - yhat) minimizes E|y - (yhat + c)|;
      KC14 measured the analogous log-target trick alone worth −36 MAE on
      Allstate (the trainer flags the skew but had no post-fit correction).
    * rmse — variance scaling: f* = sum(yhat*y)/sum(yhat^2), the
      regression-through-origin slope minimizing sum((y - f*yhat)^2).
    * rmspe — shrinkage: f* = sum(yhat/y)/sum(yhat^2/y^2) over the nonzero
      targets (the zero-exclusion convention), minimizing
      sum((1 - f*yhat/y)^2); KC15 measured 0.9351 → −0.0116 sealed RMSPE
      on Rossmann for exactly this factor.

    Returns the alignment record (replay data) or None when the metric has
    no scalar alignment (auc/qwk/logloss/brier — rank- or
    likelihood-based, invariant to nothing useful here) or the correction
    is undefined (a degenerate denominator). Deterministic: medians,
    closed forms, no search.
    """
    predictions = np.asarray(valid_predictions, dtype=float).ravel()
    values = np.asarray(y_valid, dtype=float)
    if metric == "mae":
        # The L1-optimal location shift.
        return {"kind": "median_shift", "shift": float(np.median(values - predictions))}
    if metric == "rmse":
        denominator = float(np.sum(predictions * predictions))
        if denominator <= 0.0:
            return None
        return {"kind": "variance_scaling", "factor": float(np.sum(predictions * values) / denominator)}
    if metric == "rmspe":
        nonzero = values != 0
        if not nonzero.any():
            return None
        ratios = predictions[nonzero] / values[nonzero]
        denominator = float(np.sum(ratios * ratios))
        if denominator <= 0.0:
            return None
        # KC15's RMSPE-optimal shrinkage, measured 0.9351 on Rossmann.
        return {"kind": "rmspe_shrinkage", "factor": float(np.sum(ratios) / denominator)}
    return None


def _apply_metric_alignment(predictions, alignment):
    """Replay the recorded alignment exactly: predictions + shift, or x factor."""
    if not alignment:
        return predictions
    if alignment.get("kind") == "median_shift":
        return np.asarray(predictions) + alignment["shift"]
    return np.asarray(predictions) * alignment["factor"]


# --- Fix wave 7 (KC14 CTP / KC12): the budget-scaled LightGBM refit -------------

#: Cell-count tiers for the final LightGBM refit. The candidate fits keep
#: their pinned 120 rounds / 31 leaves at any size (the budget gates them);
#: the REFIT runs at full data size and KC14 measured it structurally
#: unrunnable there: "200k x 202 structurally unrunnable — prework 1197s +
#: refit exceeds 3600s max" while KC12 pinned the same wall at 500kx469
#: (1250.9s completed, 1M OOM). Above 20M matrix cells the refit scales to
#: 40 rounds / 15 leaves; above 80M to 20 / 15 (KC12's 234M-cell rung lands
#: in the deep tier). Deterministic in the cell count, disclosed in the
#: report, recorded in the artifact for byte-identical replay.
_REFIT_SCALE_CELLS = 20_000_000
_REFIT_SCALE_DEEP_CELLS = 80_000_000
#: Safety multiple on the estimated scaled-refit cost before attempting the
#: refit (the estimate is a first-order rows x rounds x leaves scaling of the
#: measured inner fit; the derive/encoder passes it does not model get the
#: slack).
_REFIT_ESTIMATE_FACTOR = 1.5


def _scaled_refit_params(cells):
    """(rounds, leaves) for a refit of ``cells`` matrix cells (fix wave 7)."""
    if cells > _REFIT_SCALE_DEEP_CELLS:
        return (20, 15)
    if cells > _REFIT_SCALE_CELLS:
        return (40, 15)
    return (120, 31)


def _plan_boost_refit(train_rows_count, fit_rows_count, inner_seconds, width, native, deadline):
    """Plan the LightGBM final refit: scaled params, or the inner-fit model.

    Called with the INNER-fit encoder state's matrix width (deterministic;
    the refit's own state can differ only in category fills, never in the
    plan), the measured inner-fit wall seconds, and the run deadline. When
    the scaled refit is still estimated to exceed the remaining budget,
    the plan falls back to the INNER-FIT model — the already-fitted
    candidate artifact, disclosed in the report and replayed by
    verify_training_run from the recorded mode. The default small-data
    plan (120/31, mode "full") changes nothing: no scaling, no fallback.
    """
    cells = train_rows_count * width
    rounds, leaves = _scaled_refit_params(cells)
    plan = {"mode": "full", "rounds": rounds, "leaves": leaves, "cells": cells,
            "native": bool(native)}
    if (rounds, leaves) == (120, 31):
        return plan
    remaining = deadline - time.monotonic()
    estimate = (inner_seconds * (train_rows_count / max(1, fit_rows_count))
                * (rounds / 120) * (leaves / 31) * _REFIT_ESTIMATE_FACTOR)
    if estimate >= remaining:
        plan["mode"] = "inner_fit_fallback"
        plan["estimated_seconds"] = estimate
    return plan


def harness_payload(dataset: str, rows: list[dict], target: str, *,
                    test_partition_columns: list[str] | None = None):
    """Primary harness payload with the label pinned.

    Without the pinned label the value-based leakage screens have no target to test
    against and harmless-named leaks pass straight through.

    Fix wave 6 (R12 §4, wiring (a)): ``test_partition_columns`` feeds the
    train-only metadata channel (KC11 §3.3) — the column names the declared
    test/holdout partition actually carries, so the presence-based
    ``core_stat_train_only_columns`` screen can fire in real flows at all
    (R12's W2f probe: the channel was fed by no studio caller, so the screen
    was silent everywhere outside direct harness calls). Absent (the default)
    keeps every pre-wave-6 payload byte-identical.
    """
    metadata: dict[str, Any] = {"target_column": target}
    if test_partition_columns is not None:
        metadata[TRAIN_ONLY_TEST_COLUMNS_KEY] = test_partition_columns
    request = OrchestrationRequest(dataset_name=dataset, rows=rows, include_secondary_perspectives=False,
                                   metadata=metadata)
    return HarnessOrchestrator().orchestrate(request).primary_harness


def _partition_present_columns(rows) -> list[str]:
    """Columns the partition actually carries, by presence (Fix wave 6, R12 §4).

    The SplitManifest declares ONE column list for both partitions (no
    per-partition schema exists — FIX-8's deviation 1), so the test side's
    schema is measured by value presence: a column whose every test value is
    null is the in-snapshot shape of KC11's test-CSV-without-Descript. Sorted
    for byte-identical replay.
    """
    present: set[str] = set()
    for row in rows:
        for column, value in row.items():
            if column not in present and not _is_null(value):
                present.add(column)
    return sorted(present)


def confirmed_policy_overrides(payload, confirmed=()) -> dict[str, str]:
    """Confirmed columns that override identifier-policy domain rules (fix wave 3).

    KC5 §3.5 measured the broken escape hatch: ``confirmed_features:
    ["MGR_ID"]`` did not lift the trainer's refusal because the hatch was
    implemented for value-based screens only, while the block came from a
    ``what_to_ignore`` domain rule ("High-cardinality surrogate identifiers
    memorize rows"). The trainer now honours the confirmation at its own
    intake and reports each override here — ``check``'s exit-2 policy list
    is unchanged; overriding is the operator's explicit, recorded choice.
    """
    overrides: dict[str, str] = {}
    for guidance in payload.what_to_ignore:
        for column in guidance.matched_columns:
            if column in confirmed and column not in overrides:
                overrides[column] = f"domain rule: {guidance.reason[:160]}"
    return overrides


def leakage_exclusions(payload, *, allow_protected: bool = False, confirmed=()) -> dict[str, str]:
    """Columns a model must not use, each with the reason. Shared by training and notebook checks."""
    reasons: dict[str, str] = {}
    for guidance in payload.what_to_ignore:
        for column in guidance.matched_columns:
            if column in confirmed:
                # Fix wave 3 (KC5 §3.5): confirmed features override the
                # identifier-policy domain rules at the TRAINER's intake
                # (notebook.check never passes confirmed, so `check`'s
                # exit-2 list is untouched); the override is reported via
                # confirmed_policy_overrides so the run records it.
                continue
            reasons.setdefault(column, f"domain rule: {guidance.reason[:160]}")
    for gate in payload.gate_results:
        if not gate.passed and gate.severity == "blocker" and "leak" in (gate.gate_id + gate.details).lower():
            for column in gate.affected_columns:
                reasons.setdefault(column, f"{gate.gate_id}: known only after the outcome")
        if not allow_protected:
            for column in (gate.evidence or {}).get("direct_protected") or []:
                reasons.setdefault(column, f"{gate.gate_id}: protected attribute")
    # Value-based screens catch leaks whose names look harmless.
    for finding in payload.real_data_findings:
        if finding.finding_id == "core_stat_target_leakage_auroc":
            for record in finding.metric_value["all_offenders"]:
                if record["feature"] not in confirmed:
                    reasons.setdefault(record["feature"],
                                       f"alone predicts the label (AUROC {record['auroc']}); likely leakage")
        elif finding.finding_id == "core_stat_target_leakage_auroc_review":
            # Review tier (AUROC 0.85-0.95, info severity): exclude-unless-confirmed.
            # The band's offenders are reported one by one, so each is excluded one
            # by one — a borderline leak must not ride into the matrix behind a
            # confirmed neighbour; genuinely strong features stay reachable via
            # confirmed_features.
            for record in finding.metric_value["all_offenders"]:
                if record["feature"] not in confirmed:
                    reasons.setdefault(record["feature"],
                                       f"alone predicts the label (AUROC {record['auroc']}); review-tier leak suspect")
        elif finding.finding_id == "core_stat_target_leakage_te_fingerprint":
            # Wave 1, Item 2: the in-loop target-encoding value signature —
            # exclude-unless-confirmed exactly like the AUROC tiers. The screen
            # fires on the value fingerprint (values equal per-category label
            # means), so a `_te` suffix is neither required nor sufficient.
            for record in finding.metric_value["all_offenders"]:
                if record["feature"] not in confirmed:
                    reasons.setdefault(
                        record["feature"],
                        f"equals the per-category label means of '{record['encoded_from']}' "
                        f"({record['match_share']:.0%} of rows): in-loop target encoding",
                    )
        elif finding.finding_id == "core_stat_target_identity_datetime_leak":
            # Fix wave 6 (R12 §4, wiring (1)): the wave-3 datetime target-
            # identity joins the exclude-unless-confirmed family — the suspect
            # is the column the target is computed FROM (KC7: trip_duration ==
            # dropoff_datetime - pickup_datetime passed every screen while the
            # sealed score read the clock, not the trip). R12's W3 probe
            # measured the entire identity family as findings-only at intake.
            for record in finding.metric_value["all_offenders"]:
                if record["column"] not in confirmed:
                    reasons.setdefault(
                        record["column"],
                        f"datetime identity {record['identity']} (KC7: the taxi dropoff "
                        f"case) — the target is computed from this column",
                    )
        elif finding.finding_id == "core_stat_target_identity_sum_leak":
            # Fix wave 6 (R12 §4, wiring (1)): the wave-5 CRITICAL sum
            # identity — every identity member is the target's definition,
            # not a feature (KC9: count == casual + registered held on
            # 10,886/10,886 rows and the leak probe sealed 0.02206 RMSLE
            # while every screen stayed silent; R12's W1 probe measured the
            # trainer still sealing 0.000044 vs honest 40.23).
            for record in finding.metric_value["all_offenders"]:
                for column in record["columns"]:
                    if column not in confirmed:
                        reasons.setdefault(
                            column,
                            f"the target IS the exact sum {record['identity']} "
                            f"(KC9: the Bike count = casual + registered case)",
                        )
        elif finding.finding_id == "core_stat_target_leakage_multiclass_label_map":
            # Fix wave 6 (R12 §4, wiring (1)): the wave-5 CRITICAL label map —
            # a string feature whose every level carries exactly one k>2
            # target class is the answer in disguise (KC11: Descript rode the
            # SF-Crime matrix to inner logloss 0.02505 vs honest 2.20349,
            # R12's W2 probe). Exclude-unless-confirmed exactly like the AUROC
            # family the binary regime already had.
            for record in finding.metric_value["all_offenders"]:
                if record["feature"] not in confirmed:
                    reasons.setdefault(
                        record["feature"],
                        f"deterministic label map of the {record['classes']}-class target "
                        f"(KC11: the Descript case)",
                    )
        elif finding.finding_id == "core_stat_train_only_columns":
            # Fix wave 6 (R12 §4, wiring (1)+(3)): the wave-5 train-only catch
            # — a column that exists only in the fit partition has no
            # prediction-time availability by construction (KC11: Descript +
            # Resolution, caught by presence via the test_partition_columns
            # channel). Warning tier, exclude-unless-confirmed like the rest
            # of the family; the escape hatch covers the by-design cases.
            for column in finding.metric_value["train_only_columns"]:
                if column not in confirmed:
                    reasons.setdefault(
                        column,
                        "exists only in the fit partition (train-only; KC11: the "
                        "Descript/Resolution case)",
                    )
    return reasons


def _domain_exclusions(rows, config, manifest, *, return_payload: bool = False,
                       test_partition_columns: list[str] | None = None):
    payload = harness_payload(manifest.dataset, rows, manifest.target,
                              test_partition_columns=test_partition_columns)
    prohibited = set(config.unavailable) | set(
        leakage_exclusions(payload, allow_protected=config.allow_protected, confirmed=config.confirmed_features))
    if return_payload:
        # Fix wave 3 (KC5 §3.5): the trainer needs the payload itself to
        # report which confirmed_features overrode identifier-policy rules
        # without a second harness pass; the default keeps the shared
        # 2-tuple contract (studio.scarcity unpacks it positionally).
        return payload.industry.value, prohibited, payload
    return payload.industry.value, prohibited


# Competition fix wave 1 (KC1 A4 probe): the trainer used the profiler's own
# identifier column ('Id') as a feature — no flag, exit 0 — while `check`
# excluded it from safe features. The exclusion below mirrors `check`'s
# identifier rule (dtype 'identifier' OR the 'identifier' semantic tag) plus a
# near-unique VALUE test KC2 makes mandatory: the name-based tag misfires on
# real features (KC2 measured GMSC's low-cardinality count columns
# NumberOfTime30-59DaysPastDueNotWorse etc. all carrying the tag), which a
# true row key never fails — keys are ~100% unique over non-null rows (the
# hash-shaped identifier screen's 0.98 bar), the misfired count columns are
# 13-28 distinct values over 150,000 rows. KC1's Id (1460/1460 unique) and
# KC2's row_id are excluded; GMSC's delinquency counts stay features.
_IDENTIFIER_UNIQUE_SHARE = 0.98


def _train_partition_profile(train, manifest):
    """One profile pass over the training partition, shared by the TE and identifier screens."""
    return profile_tabular_data(manifest.dataset, train, metadata={"target_column": manifest.target})


def _train_partition_te_exclusions(profile, train, config):
    """Columns whose values fingerprint as in-loop target encodings of the train partition.

    Wave 1, Item 2: the harness payload screens the inner-fit rows, but the
    canonical in-loop error bakes the labels of the WHOLE training partition
    (fit + inner validation — exactly the rows whose labels a global encoding
    folds into the inner CV) into the encoding. The shared
    detect_in_loop_target_encodings rule runs here on that partition; the
    sealed test partition is never consulted. Confirmed features (known to
    exist at prediction time) keep the existing escape hatch.
    """
    records = detect_in_loop_target_encodings(profile, train)
    return {record["feature"] for record in records if record["feature"] not in config.confirmed_features}


def _profiler_identifier_features(profile, config) -> list[str]:
    """Requested features the profiler types as unique row keys (escape: confirmed_features)."""
    excluded: list[str] = []
    for column in profile.columns:
        if column.name not in config.features or column.name in config.confirmed_features:
            continue
        if column.dtype != "identifier" and "identifier" not in column.semantic_tags:
            continue
        non_null = profile.row_count * (1.0 - column.null_ratio)
        if non_null > 0 and column.unique_count / non_null >= _IDENTIFIER_UNIQUE_SHARE:
            excluded.append(column.name)
    return sorted(excluded)


def _stride_sample(rows, cap):
    if len(rows) <= cap:
        return rows
    return rows[:: -(-len(rows) // cap)]


def _adversarial_validation(train, test, manifest):
    """Informational adversarial-validation finding for the trainer report (Wave 1, Item 1).

    Runs shift.compare() (call-only; the engine lives there) on the trainer's
    train/test partitions and reads its adversarial block. Two named
    interpretations, never a block:

    (a) moderate AUC on a temporal split = expected temporal/covariate drift
        (Numerai 0.87; Uber MaLTA treats it as a production signal, +3.9% AUC
        from drift-feature pruning) — informational;
    (b) near-1.0 AUC = entity/population shift per IEEE-CIS 1st place (client
        turnover, not concept drift) — the top separating features are named so
        they surface as leak suspects (Jost's fraud case: the top separating
        feature WAS the leak, TransactionDT).

    Deterministic (manifest seed); degrades to ``unavailable`` (silent, no note)
    when the optional pandas/scipy/sklearn stack is absent.
    """
    block = {"status": "unavailable", "auc": None, "top_features": [], "note": None,
             "thresholds": {"note_auc": _ADVERSARIAL_NOTE_AUC,
                            "entity_shift_auc": _ADVERSARIAL_ENTITY_SHIFT_AUC}}
    try:
        from studio.shift import compare

        # On a temporal split the split-axis column separates the partitions BY
        # CONSTRUCTION (every train date < cutoff <= every test date), so it is
        # excluded from the screen: a near-1.0 AUC on the remaining features is
        # then a real population signal, not the cutoff restated.
        ignore = [manifest.time_column] if manifest.time_column else []
        report = compare(_stride_sample(train, _ADVERSARIAL_MAX_ROWS),
                         _stride_sample(test, _ADVERSARIAL_MAX_ROWS),
                         target=manifest.target, group=manifest.group_column,
                         ignore=ignore, seed=manifest.seed)
    except (ImportError, ValueError):
        # The optional notebook stack (pandas for compare, scipy for the drift
        # tests, sklearn for the multivariate AUC) is absent: screen unavailable.
        return block
    adversarial = report.adversarial or {}
    block["auc"] = adversarial.get("auc")
    block["top_features"] = list(adversarial.get("top_features") or [])
    auc = adversarial.get("auc")
    if auc is None:
        return block  # no multivariate AUC without scikit-learn; per-feature only
    if auc < _ADVERSARIAL_NOTE_AUC:
        block["status"] = "silent"
        return block
    top = [entry["column"] for entry in block["top_features"][:3]]
    if auc >= _ADVERSARIAL_ENTITY_SHIFT_AUC:
        block["status"] = "entity_shift"
        entity_like = any(_column_name_is_entity_like(column) for column in top)
        kind = ("entity/population shift per IEEE-CIS (adversarial AUC=1 = client turnover, "
                "not concept drift)" if entity_like else
                "near-perfect train/test separation (population shift)")
        block["note"] = (
            f"adversarial validation AUC {auc:.2f} on the train/test partitions: {kind}; "
            f"top separating features {', '.join(top)} — treat them as leak suspects "
            f"(Jost's fraud case: the top separating feature WAS the leak, TransactionDT)"
        )
        return block
    block["status"] = "temporal_drift" if manifest.time_column else "covariate_drift"
    drift_kind = "expected temporal drift" if manifest.time_column else "covariate drift"
    block["note"] = (
        f"adversarial validation AUC {auc:.2f} on the "
        f"{'temporal' if manifest.time_column else 'random'} split: {drift_kind} — informational, "
        f"never a block (Numerai 0.87; MaLTA +3.9% AUC from drift-feature pruning); most "
        f"separating: {', '.join(top)}"
    )
    return block


def _resampling_lineage_actions(lineage) -> list[str]:
    """Lineage entries that record class-resampling steps, by provenance only.

    Accepts LineageEntry models, raw record dicts or bare action-id strings and
    returns the matched action ids (deterministic order). Row heuristics are
    deliberately NOT used: SMOTE interpolates, so duplicate-row and
    row-overlap screens cannot see resampling — only the recorded action can.
    Class-WEIGHT actions never match the tokens: weighting the loss is not
    resampling (JAMIA 2022 shows resampling damages calibration; class weights
    do not resample rows).
    """
    actions: list[str] = []
    for entry in lineage or ():
        if isinstance(entry, str):
            text = entry
        else:
            action_id = getattr(entry, "action_id", None)
            if action_id is None and isinstance(entry, dict):
                action_id = entry.get("action_id")
            if action_id is None:
                continue
            params = getattr(entry, "params", None)
            if params is None and isinstance(entry, dict):
                params = entry.get("params")
            text = f"{action_id} {params or ''}"
        lowered = str(text).lower()
        if any(token in lowered for token in _RESAMPLING_ACTION_TOKENS):
            action = str(getattr(entry, "action_id", None) or (entry.get("action_id") if isinstance(entry, dict) else entry))
            if action not in actions:
                actions.append(action)
    return actions


# --- Wave 5, Item 5: the rare-class policy (KC11 §3.5, the TREA finding) ------

#: The merge action's bucket label — KC11's own "__OTHER__" convention.
_RARE_CLASS_MERGE_LABEL = "__OTHER__"


def _observed_class_label(row, target):
    """The row's class label as a string, or None when the cell is missing.

    Mirrors :func:`_target`'s own missing-label contract (None or blank
    cells raise there), so the policy never counts or drops missing-label
    rows: they keep failing exactly as they always have.
    """
    value = row.get(target)
    if value is None or str(value).strip() == "":
        return None
    return str(value)


def _relabel_rare_classes(rows, target, rare):
    """Copy-on-write relabel of the rare-class rows into the merge bucket."""
    return [
        {**row, target: _RARE_CLASS_MERGE_LABEL}
        if _observed_class_label(row, target) in rare else row
        for row in rows
    ]


def _rare_class_plan(train, test, config, manifest):
    """The declared rare-class policy's verdict (fix wave 5, KC11 §3.5).

    KC11 measured the 6-row TREA class killing EVERY temporal split of the
    878k SF-Crime mirror through the old "classification requires two
    training classes and no unseen evaluation label" gate — the rare-class
    shape KC5's binary-era gate was never meant to judge. This function
    plans the policy over the run's two partitions WITHOUT touching any
    row; the callers drop or relabel rows (keeping their position
    bookkeeping aligned):

    * ``"fail"`` (default): a no-op — ``(None, frozenset())``; the hard
      gate downstream stays exactly as it was, byte-identical.
    * ``"exclude"``: every class with fewer than
      ``config.rare_class_min_rows`` rows is named in ``dropped_labels``;
      the caller drops those rows from fitting AND test scoring.
    * ``"merge"``: the rare classes pool into the ``__OTHER__`` bucket; a
      bucket still under the threshold is itself excluded (a 6-row bucket
      is exactly the 6-row TREA problem again), so its classes land in
      ``dropped_labels`` instead.

    Class counts are taken over BOTH partitions: the run must score the
    test labels anyway (the no-unseen-evaluation-label contract reads
    them), and a class absent from the fit partition is precisely the
    failure the policy exists to defuse. Rows with missing labels are
    never counted — :func:`_target` keeps refusing them loudly.

    Returns ``(block, dropped_labels)``: the block is the disclosed report
    note (None for the default action); ``dropped_labels`` is the set of
    classes whose rows must leave both partitions. A merge that keeps its
    bucket returns an empty ``dropped_labels`` and the caller relabels the
    block's ``rare_classes`` into the bucket instead.
    """
    if config.rare_class_action == "fail":
        return None, frozenset()
    target = manifest.target
    min_rows = config.rare_class_min_rows
    counts: Counter[str] = Counter()
    for rows in (train, test):
        for row in rows:
            if (label := _observed_class_label(row, target)) is not None:
                counts[label] += 1
    rare = {label: count for label, count in sorted(counts.items()) if count < min_rows}
    evidence = ("KC11 §3.5: the 6-row TREA class killed every temporal split of the 878k SF-Crime "
                "mirror through the 'classification requires two training classes and no unseen "
                "evaluation label' gate")
    if not rare:
        # Declared policy, nothing to do: report the clean verdict so the
        # operator knows the threshold was enforced and found no rare classes
        # (the label-maturity audit's clean-block precedent).
        block = {"status": "clean", "action": config.rare_class_action, "min_rows": min_rows,
                 "rare_classes": {}, "dropped_rows": {"train": 0, "test": 0},
                 "evidence": evidence, "warning": None}
        return block, frozenset()

    if config.rare_class_action == "merge" and sum(rare.values()) >= min_rows:
        # The bucket clears the threshold: keep every rare row, relabeled.
        block = {"status": "merged", "action": "merge", "min_rows": min_rows,
                 "rare_classes": rare,
                 "merged_rows": {"train": sum(1 for row in train if _observed_class_label(row, target) in rare),
                                 "test": sum(1 for row in test if _observed_class_label(row, target) in rare)},
                 "evidence": evidence,
                 "warning": (
                     f"rare classes {sorted(rare)} (each < {min_rows} rows) merged into the "
                     f"'{_RARE_CLASS_MERGE_LABEL}' bucket ({sum(rare.values())} rows) by "
                     f"rare_class_action=merge — the bucket must still survive every split like any "
                     f"class; if it trips the unseen-label gate, rare_class_action=exclude is the "
                     f"guaranteed-safe action ({evidence})"
                 )}
        return block, frozenset()

    # "exclude", or a merge whose bucket is still under the threshold: the
    # rare rows leave fitting AND test scoring, disclosed per class.
    dropped_labels = frozenset(rare)
    dropped_rows = {
        "train": sum(1 for row in train if _observed_class_label(row, target) in dropped_labels),
        "test": sum(1 for row in test if _observed_class_label(row, target) in dropped_labels),
    }
    if config.rare_class_action == "merge":
        detail = (
            f"rare classes {sorted(rare)} pooled into the '{_RARE_CLASS_MERGE_LABEL}' bucket by "
            f"rare_class_action=merge, but the bucket's {sum(rare.values())} rows still fall under "
            f"rare_class_min_rows={min_rows}, so its rows were excluded instead — a "
            f"{sum(rare.values())}-row bucket is exactly the KC11 TREA problem again"
        )
    else:
        detail = (f"classes {sorted(rare)} (each < {min_rows} rows) excluded from fitting and "
                  f"test scoring by rare_class_action=exclude")
    block = {"status": "excluded", "action": config.rare_class_action,
             "min_rows": min_rows, "rare_classes": rare, "dropped_rows": dropped_rows,
             "evidence": evidence,
             "warning": (
                 f"{detail} ({dropped_rows['train']} train, {dropped_rows['test']} test rows) — "
                 f"best-effort, never a guarantee: a surviving class can still be lost to split "
                 f"geometry; raise rare_class_min_rows if so, or set rare_class_action='fail' to "
                 f"restore the hard unseen-label gate ({evidence})"
             )}
    return block, dropped_labels


# --- Wave 2, Item 1: label maturity (Report 11 F8; R1 item 8 / R2 item 11) ------
#
# Per-domain default maturation windows: provisional defaults, explicitly
# labeled "provisional, confirm profile" — the same pattern the supply-chain
# harness uses for the OTIF 95% target (a named profile is a benchmark, a
# default is a placeholder pending the domain profile). The fraud entry
# encodes the chargeback maturation of Report 11 F8 (median 7-day delay, 15%
# never mature; naive AUC-PR 0.158 vs 0.930 with 14-day-matured labels), the
# credit entry the 90+ days-past-due default definition, the readmission
# entry the 30-day readmission horizon. Consumed by the flag-only path: the
# trainer flags — never excludes — on provisional defaults alone.
_LABEL_MATURATION_WINDOWS: dict[str, dict[str, object]] = {
    "fraud": {
        "days": 14,
        "profile": "provisional_default",
        "source": (
            "fraud chargeback maturation window (median 7-day chargeback delay, 15% never mature; "
            "naive AUC-PR 0.158 vs 0.930 with 14-day-matured labels, Report 11 F8) - provisional, "
            "confirm profile"
        ),
    },
    "credit": {
        "days": 90,
        "profile": "provisional_default",
        "source": "credit default maturation window (90+ days-past-due default definition) - provisional, confirm profile",
    },
    "readmission": {
        "days": 30,
        "profile": "provisional_default",
        "source": "readmission maturation window (30-day readmission horizon) - provisional, confirm profile",
    },
}


def _epoch_tick(value) -> float | None:
    """Tolerant epoch-seconds parse for label-maturity arithmetic (None when unparseable).

    Unlike studio.missingness._timestamp this never raises: the maturity audit
    treats an unparseable event/arrival cell as "not yet matured" instead of
    aborting the training run. Naive values denote UTC.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        point = value
    elif isinstance(value, date):
        point = datetime.combine(value, datetime.min.time())
    elif isinstance(value, str):
        try:
            point = datetime.fromisoformat(value.strip())
        except ValueError:
            return None
    else:
        return None
    if point.tzinfo is None:
        point = point.replace(tzinfo=timezone.utc)
    try:
        return point.timestamp()
    except (OSError, OverflowError, ValueError):
        return None


def _banking_maturity_hint(payload):
    """The banking harness's BNK-FIND-15 label-maturity finding, when it fired.

    Wave 2, Item 1(d): without declared maturity metadata the trainer still
    flags the pattern when the domain harness already detects it
    heuristically (origination/disbursement-date + observation-window
    columns). The upgraded finding carries ``maturation_recommended_days``
    and the label style, so the trainer's flag cites the harness verdict
    instead of re-implementing a second heuristic.
    """
    for finding in getattr(payload, "real_data_findings", None) or ():
        if getattr(finding, "finding_id", None) == "BNK-FIND-15":
            return finding
    return None


def _label_maturity_audit(rows, manifest, config, hint):
    """Named immature-label finding; exclusion only on declared metadata.

    A row's label is mature when it can have arrived by the snapshot as-of
    time R — the latest observable event/label-arrival timestamp in the
    snapshot, the data's own "today". Two determination modes:

    - declared arrivals (``config.label_available_time``): mature iff the row
      carries a parseable label-arrival timestamp at or before R. A missing
      arrival timestamp is the never-maturing case (Report 11 F8's 15%) and
      is flagged immature deliberately: that label is either still censored
      or a permanent false negative.
    - declared or provisional window: mature iff
      ``event_time + maturation_window <= R``. Threshold selection happens at
      the snapshot's today, not at the train/test boundary (Report 11:
      "labels matured >= N days before threshold selection"), and with the
      snapshot drawn as of the split cutoff this is exactly the
      ``event_time + maturation_window > cutoff`` rule.

    Exclusion (from fit, inner validation, final refit and test scoring)
    happens ONLY when the user declared the window/arrival column; on the
    harness heuristic alone (BNK-FIND-15) the finding is flag-only — no
    false-positive blocking (R2 item 11 risk note). Returns ``(block,
    immature_positions)``: the block is None when the audit is silent (no
    time axis, no declaration, no heuristic hit, or no matured-window breach);
    ``immature_positions`` is nonempty only in exclusion mode.
    """
    arrival_col = config.label_available_time
    event_col = manifest.time_column
    declared_window = config.maturation_window_days
    if arrival_col is not None and arrival_col not in set(manifest.columns):
        raise ValueError(f"label_available_time column {arrival_col!r} is missing from the snapshot")
    if arrival_col is None and event_col is None:
        if declared_window is not None:
            raise ValueError("maturation_window_days requires a time column or a label_available_time column")
        return None, frozenset()
    declared = declared_window is not None or arrival_col is not None
    window_days: int | None = None
    window_source: str | None = None
    domain: str | None = None
    provisional = False
    evidence = ("Report 11 F8: fraud labels mature at median 7-day chargeback delay, 15% never mature; "
                "naive training on labels-known-today measured AUC-PR 0.158 vs 0.930 with 14-day-matured "
                "labels (synthetic fixed-seed)")
    if not declared:
        # Flag-only path: the banking harness must already have flagged the
        # pattern; its recommended window (14-day fraud / 90-day credit) is
        # provisional and only ever names rows — never excludes them.
        if hint is None or event_col is None:
            return None, frozenset()
        metric = getattr(hint, "metric_value", None) or {}
        recommended = metric.get("maturation_recommended_days")
        style = str(metric.get("label_style") or "")
        if not recommended:
            return None, frozenset()
        window_days = int(recommended)
        entry = _LABEL_MATURATION_WINDOWS.get(style)
        window_source = str(entry["source"]) if entry else (
            f"provisional {window_days}-day harness-recommended maturation window - confirm profile")
        domain = style or None
        provisional = True
    elif arrival_col is None:
        window_days = declared_window
        window_source = "config.maturation_window_days"

    # Snapshot as-of time: the latest observable event/arrival timestamp.
    reference = None
    for row in rows:
        for column in (event_col, arrival_col):
            if column is None:
                continue
            tick = _epoch_tick(row.get(column))
            if tick is not None and (reference is None or tick > reference):
                reference = tick
    if reference is None:
        # Nothing timestamped is measurable: no maturity verdict is possible.
        return None, frozenset()

    immature: set[int] = set()
    window_seconds = window_days * 86400 if window_days is not None else None
    for index, row in enumerate(rows):
        if arrival_col is not None:
            arrival = _epoch_tick(row.get(arrival_col))
            if arrival is None or arrival > reference:
                immature.add(index)
        else:
            event = _epoch_tick(row.get(event_col))
            if event is None or event + window_seconds > reference:
                immature.add(index)

    train_hits = sum(1 for index in manifest.train_indices if index in immature)
    test_hits = sum(1 for index in manifest.test_indices if index in immature)
    mode = ("declared_arrivals" if arrival_col is not None
            else "declared_window" if declared_window is not None
            else "harness_heuristic")
    if not train_hits and not test_hits:
        if not declared:
            return None, frozenset()
        # Declared metadata with nothing to exclude: report the clean verdict
        # so the operator knows the window was enforced and found no breaches.
        return {"status": "clean", "mode": mode, "window_days": window_days,
                "window_source": window_source, "provisional": provisional, "domain": domain,
                "event_time_column": event_col, "label_available_time": arrival_col,
                "reference_time": datetime.fromtimestamp(reference, tz=timezone.utc).isoformat(),
                "train_rows_flagged": 0, "test_rows_flagged": 0, "evidence": evidence, "warning": None}, frozenset()

    reference_iso = datetime.fromtimestamp(reference, tz=timezone.utc).isoformat()
    if declared:
        status = "excluded"
        if arrival_col is not None:
            detail = (f"their label arrival timestamps are missing (the never-maturing 15%) or "
                      f"after the snapshot as-of time {reference_iso}")
        else:
            detail = (f"event_time + {window_days} days exceeds the snapshot as-of time {reference_iso}, "
                      f"so their labels cannot have matured")
        warning = (
            f"immature-label rows excluded: {train_hits + test_hits} ({train_hits} train, {test_hits} test) - "
            f"{detail}; naive training on labels-known-today measured AUC-PR 0.158 vs 0.930 with matured "
            f"labels (Report 11 F8) - fitting and test scoring are restricted to matured rows"
        )
    else:
        status = "flagged"
        warning = (
            f"immature-label rows flagged: {train_hits + test_hits} ({train_hits} train, {test_hits} test) - "
            f"within the provisional {window_days}-day {domain} maturation window their labels cannot have "
            f"matured by the snapshot as-of time {reference_iso}; training on them naively measured "
            f"AUC-PR 0.158 vs 0.930 with matured labels (Report 11 F8). Window is provisional - confirm "
            f"profile; declare config.maturation_window_days (or label_available_time) to exclude them"
        )
    block = {
        "status": status, "mode": mode, "window_days": window_days,
        "window_source": window_source, "provisional": provisional, "domain": domain,
        "event_time_column": event_col, "label_available_time": arrival_col,
        "reference_time": reference_iso,
        "train_rows_flagged": train_hits, "test_rows_flagged": test_hits,
        "evidence": evidence, "warning": warning,
    }
    return block, (frozenset(immature) if declared else frozenset())


#: Fix wave 4 (R11 §4.3): input-column arity per derived operation; every
#: operation not listed consumes exactly one column.
_DERIVED_COLUMN_COUNTS = {"difference": 2, "abs_datetime_difference": 2, "haversine": 4}

#: Datetime-sourced operations (the calendar parts and the datetime
#: difference) may read the manifest's protected time column — the same
#: allowance day_of_week has always had; every other operation reads only
#: declared training features.
_DATETIME_SOURCE_OPERATIONS = frozenset(
    {"day_of_week", "hour_of_day", "month", "year", "abs_datetime_difference"}
)


def _validate_features(manifest, config, prohibited):
    protected = {manifest.target, manifest.group_column, manifest.time_column}
    if len(set(config.features)) != len(config.features):
        raise ValueError("training feature names must be unique")
    if unknown := set(config.features) - set(manifest.columns):
        raise ValueError(f"unknown features: {sorted(unknown)}")
    # Fix wave 7 (KC15): the entity opt-in. A declared entity must be a
    # training feature or the manifest's group column; declaring the split's
    # group key as an entity opts it INTO the matrix (the one way a
    # protected split key ever becomes a feature — KC15's Rossmann case:
    # Store both defines the per-store split and carries the per-entity
    # signal). Leakage prohibitions are NOT relaxed: a prohibited entity
    # column keeps raising (confirmed_features remains the escape hatch).
    entities = set(config.entity_columns)
    invalid_entities = entities - set(config.features) - (
        {manifest.group_column} if manifest.group_column else set())
    if invalid_entities:
        raise ValueError(
            f"entity_columns must be training features or the manifest's group column: "
            f"{sorted(invalid_entities)} (KC15: the entity IS a grouping variable — declare "
            f"the column as a feature, or as the split's group key)"
        )
    if manifest.group_column and manifest.group_column in entities:
        protected.discard(manifest.group_column)
    if rejected := set(config.features).intersection(protected | prohibited):
        raise ValueError(
            f"training features are target, split keys or excluded by policy: {sorted(rejected)} "
            "(leakage-screen hits can be kept via confirmed_features if they exist at prediction time; "
            "protected attributes via allow_protected)"
        )
    names = set(manifest.columns)
    for spec in config.derived:
        if spec.operation == "rolling_stat":
            # Fix wave 7 (KC15): columns = [value, entity, *group keys]. The
            # value is an ordinary training feature; the entity/group keys
            # may additionally read the manifest's group column — the rolling
            # OUTPUT rides the matrix, the key never does, exactly like the
            # datetime ops reading the protected time column. The causal
            # order is the manifest's time column (checked at derive time,
            # the lag contract).
            sources = set(config.features) | (
                {manifest.group_column} if manifest.group_column else set())
            valid = (spec.name not in names
                     and 2 <= len(spec.columns) <= 4
                     and spec.columns[0] in set(config.features)
                     and set(spec.columns[1:]).issubset(sources)
                     and not set(spec.columns).intersection(prohibited | {manifest.target}))
        else:
            count = _DERIVED_COLUMN_COUNTS.get(spec.operation, 1)
            valid = (spec.name not in names and len(spec.columns) == count
                     and set(spec.columns).issubset(
                         set(config.features)
                         | ({manifest.time_column} if spec.operation in _DATETIME_SOURCE_OPERATIONS else set())
                     )
                     and not set(spec.columns).intersection(prohibited | {manifest.target, manifest.group_column}))
        if not valid:
            raise ValueError(f"invalid or unavailable inputs for derived feature {spec.name!r}")
        names.add(spec.name)


def _latlon_feature_pairs(features: list[str]) -> list[tuple[str, str]]:
    """(lat, lon) column-name pairs among the config's features, from the
    ``<prefix><lat|lon>`` naming rule (KC7 3) — the same suffix regex the
    prep-side haversine suggestion pairs with (prep_session's
    ``_latlon_point_pairs``), over feature names here. First column wins
    within a prefix, sorted prefixes (deterministic; haversine is symmetric
    so pair order is text-only)."""
    from studio.prep_session import _LAT_LON_SUFFIX_RE

    points: dict[str, dict[str, str]] = {}
    for name in features:
        match = _LAT_LON_SUFFIX_RE.match(name.lower())
        if match is None:
            continue
        prefix = match.group("prefix").strip("_")
        kind = "lat" if match.group("kind") in ("lat", "latitude") else "lon"
        points.setdefault(prefix, {}).setdefault(kind, name)
    return [
        (point["lat"], point["lon"])
        for prefix, point in sorted(points.items())
        if "lat" in point and "lon" in point
    ]


def _spanning_datetime_samples(rows, time_column):
    """Parsed datetime stamps at five positions spread across the partition.

    The discover path's first-five-distinct sample is chronologically
    biased: on time-ordered data (Bike Sharing's 2011→2012 hours) it never
    leaves the partition's opening weeks, so a part that only varies across
    years is invisible to it. This companion sample reads the time column
    at the head, three equidistant interior positions and the tail — the
    coarsest deterministic sweep that sees the whole span. Unparseable
    cells yield None and the caller skips them, the same way the derive
    itself skips them.
    """
    if not rows:
        return []
    positions = sorted({0, len(rows) // 4, len(rows) // 2, 3 * len(rows) // 4, len(rows) - 1})
    return [parse_datetime(rows[position].get(time_column)) for position in positions]


def _propose_features(rows, manifest, config):
    ranked = []
    for column in config.features:
        observed = {value for row in rows if (value := parse_dirty_numeric(row.get(column))) is not None}
        if len(observed) > 2:
            ranked.append((-len(observed), column))
    numeric = [column for _, column in sorted(ranked)]
    specs = [("log_abs", [column]) for column in numeric[:2]]
    if len(numeric) >= 2:
        specs.append(("difference", numeric[:2]))
    if numeric and manifest.time_column:
        specs.append(("lag", [numeric[0]]))
    # Fix wave 4 (R11 §4.3 / §6 item 3, KC7 3): the discover path can now
    # emit the derived-feature vocabulary the prep layer already proposes —
    # hour_of_day and month from the manifest's time column (hour-of-day is
    # half of KC7's +0.112 sealed RMSLE), haversine from lat/lon feature
    # pairs (the other half). Deliberately NOT auto-proposed:
    # abs_datetime_difference — KC7's trip-duration target was exactly
    # |dropoff - pickup|, so proposing it would manufacture the campaign's
    # own headline leak (the same reason prep's suggest never proposes
    # datetime_difference; FIX-5's target-identity screen pairs with the
    # op when it is configured explicitly). The calendar-part proposals
    # require every sampled distinct time-column value to parse as a
    # datetime spanning >= 2 distinct stamps — an integer event-day or
    # constant key column proposes nothing.
    if manifest.time_column:
        seen: list[Any] = []
        for row in rows:
            raw = row.get(manifest.time_column)
            if raw not in seen:
                seen.append(raw)
            if len(seen) == 5:
                break
        stamps = [parse_datetime(raw) for raw in seen]
        if seen and all(stamp is not None for stamp in stamps) and len(set(stamps)) >= 2:
            specs.append(("hour_of_day", [manifest.time_column]))
            specs.append(("month", [manifest.time_column]))
            # Fix wave 5 (KC9 §gap 1): the year part is the single biggest
            # feature gap the campaign measured — −0.039 RMSLE on Bike
            # Sharing (41% of the winner gap; the +64.8% 2011→2012 mean
            # shift the non-stationarity finding reports but the vocabulary
            # could not express) — and it only earns a proposal when the
            # data actually spans years. The first-five-distinct sample
            # above cannot see that on chronological data (Bike's first
            # five stamps are all January 2011), so the year check samples
            # five positions SPREAD ACROSS the partition instead; a
            # single-year snapshot proposes nothing (a constant column),
            # and unparseable interior cells are skipped the same way the
            # derive itself skips them.
            spanned_years = {
                stamp.year
                for stamp in _spanning_datetime_samples(rows, manifest.time_column)
                if stamp is not None
            }
            if len(spanned_years) >= 2:
                specs.append(("year", [manifest.time_column]))
    pairs = _latlon_feature_pairs(config.features)
    if len(pairs) >= 2:
        (lat_a, lon_a), (lat_b, lon_b) = pairs[0], pairs[1]
        specs.append(("haversine", [lat_a, lon_a, lat_b, lon_b]))
    existing = set(manifest.columns) | {feature.name for feature in config.derived}
    return [
        Feature(name=f"discovered_{operation}_{index}", operation=operation, columns=columns)
        for index, (operation, columns) in enumerate(specs)
        if f"discovered_{operation}_{index}" not in existing
    ]


def _inner_split(rows, manifest, seed=None):
    split = build_split_manifest(
        manifest.dataset, manifest.version, rows, target=manifest.target,
        group_column=manifest.group_column, time_column=manifest.time_column,
        seed=manifest.seed if seed is None else seed, gap_seconds=manifest.gap_seconds, test_fraction=.25,
    )
    return split, [rows[index] for index in split.train_indices], [rows[index] for index in split.test_indices]


def _subset(rows, indices, history, manifest, features):
    if not features:
        return [rows[index] for index in indices]
    return _derive(history + [rows[index] for index in indices], manifest, features)[len(history):]


#: The pinned LightGBM candidate params (wave-3/5 contract; the refit may
#: scale below them under the wave-7 budget rule, never above).
_LIGHTGBM_ROUNDS = 120
_LIGHTGBM_LEAVES = 31


def _entity_columns(config, manifest):
    """Declared entity/grouping columns for encoder routing (fix wave 7, KC15).

    ``config.entity_columns`` plus the manifest's group column: an entity IS
    a grouping variable, not a measurement, so the encoder's 1000-distinct
    cap, 5%-share guard and packed-int rule do not describe it (KC15:
    Rossmann's Store — 1,115 distinct, packed 1..1115 — "rides the matrix
    as plain numeric; the per-entity signal is invisible to its typing
    rules"). Non-entity columns keep every historical guard.
    """
    entities = set(config.entity_columns)
    if manifest.group_column:
        entities.add(manifest.group_column)
    return entities


def _resolve_native(candidate, config, state):
    """The boosted candidate's native-categorical flag (KC5 §3.7 + wave 7).

    Wave-7 (KC14 Porto) strategy resolution: ``native_categorical=False``
    keeps its wave-3 meaning (force one-hot, no arbitration);
    ``categorical_strategy='onehot'`` is the explicit one-hot override;
    everything else resolves the wave-3 default — native whenever the
    encoder produced code maps. The ``'auto'`` VERDICT is decided by the
    pool's inner-split arbitration (the inner-validation scores are needed
    to choose); callers without a verdict keep the wave-3 behavior, which
    is also how pre-wave-7 reports replay byte-identically.
    """
    if candidate != "lightgbm" or not config.native_categorical:
        return False
    if not any(info["kind"] == "categorical" and "codes" in info for info in state.values()):
        return False
    return config.categorical_strategy != "onehot"


def _fit_arbitrated_categorical(fit, validation, y_valid, manifest, config, features, labels,
                                deadline, metric, scoring_task):
    """Fit BOTH categorical paths on the inner split; the better inner metric
    wins (fix wave 7, KC14 — "arbitration logic, not a fixed default").

    KC14 measured ``native_categorical=True`` as a per-dataset trap: Porto
    −0.0243 Gini vs one-hot on identical folds, Amazon +0.016 AUC. The
    arbitration resolves it per dataset, validation-only: both paths fit on
    the inner-train rows over ONE shared encoder pass, scored on the
    inner-validation rows, the better inner metric wins (ties and
    single-path timeouts go one-hot — the simpler, historically default
    matrix). Returns ``(arbitration, model, state, predictions, metrics)``
    for the winning arm; ``arbitration`` is None when there is nothing to
    arbitrate (no code maps — both paths are the same one-hot matrix).
    """
    train_set = _derive(fit, manifest, features)
    state = _fit_encoder(train_set, config.features + [item.name for item in features],
                        config.sentinels, entities=_entity_columns(config, manifest))
    if not any(info["kind"] == "categorical" and "codes" in info for info in state.values()):
        model, state = _fit_model(fit, manifest, config, features, labels, deadline,
                                  "lightgbm", native=False, encoder_state=state)
        predictions = _partition_predictions(validation, fit, manifest, config, features, model, state)
        return None, model, state, predictions, scores(y_valid, predictions, scoring_task)
    arms: dict[str, tuple | None] = {}
    for verdict in ("native", "onehot"):
        try:
            model, arm_state = _fit_model(fit, manifest, config, features, labels, deadline,
                                           "lightgbm", native=(verdict == "native"),
                                           encoder_state=state)
            predictions = _partition_predictions(validation, fit, manifest, config, features,
                                                  model, arm_state)
            arms[verdict] = (model, arm_state, predictions,
                             scores(y_valid, predictions, scoring_task))
        except TimeoutError:
            arms[verdict] = None
    if arms["native"] is None and arms["onehot"] is None:
        raise TimeoutError("both categorical paths exceeded the training budget")
    evidence = ("KC14: native_categorical=True is a per-dataset trap — Porto measured "
                "-0.0243 Gini vs one-hot on identical folds, Amazon +0.016 AUC — so "
                "auto arbitrates on the inner split, validation-only")
    if arms["native"] is None:
        winner = "onehot"
        reason = "the native path timed out at the run budget; the one-hot path completed"
    elif arms["onehot"] is None:
        winner = "native"
        reason = "the one-hot path timed out at the run budget; the native path completed"
    else:
        native_score = arms["native"][3].get(metric)
        onehot_score = arms["onehot"][3].get(metric)
        # Ties go to one-hot: the simpler, historically default matrix.
        winner = ("native" if _selection_improves(native_score, onehot_score, metric)
                  else "onehot")
        reason = (f"inner {metric}: native {native_score!r} vs one-hot {onehot_score!r} "
                  f"({metric} {'higher' if metric in _SELECTION_HIGHER_IS_BETTER else 'lower'} wins)")
    arbitration = {"winner": winner, "selection_metric": metric, "reason": reason,
                   "evidence": evidence,
                   "native_inner": (arms["native"][3].get(metric) if arms["native"] else None),
                   "onehot_inner": (arms["onehot"][3].get(metric) if arms["onehot"] else None)}
    model, arm_state, predictions, metrics = arms[winner]
    return arbitration, model, arm_state, predictions, metrics


def _fit_model(train, manifest, config, derived, labels, deadline, candidate="linear", *,
               native=None, encoder_state=None, rounds=None, leaves=None):
    """Fit one candidate over the encoded matrix.

    Fix wave 7 knobs (all default to the historical behavior):

    * ``entities`` — the declared entity columns route to the categorical
      path regardless of the measurement-scale guards (KC15: Store's
      per-entity signal was invisible to the typing rules).
    * ``native`` — the categorical path for the boosted candidate:
      None resolves the wave-3 rule (native_categorical + code maps, minus
      an explicit onehot strategy); True/False are the arbitration verdict
      and the verify-replay verdict, read from the recorded model stamp.
    * ``encoder_state`` — reuse a pre-fit encoder (the arbitration fits
      both paths over ONE encoder pass; the state is path-independent).
    * ``rounds``/``leaves`` — budget-scaled LightGBM refit parameters
      (KC14 CTP/KC12); None keeps the pinned 120/31.
    """
    train_set = _derive(train, manifest, derived)
    columns = config.features + [item.name for item in derived]
    state = (encoder_state if encoder_state is not None
              else _fit_encoder(train_set, columns, config.sentinels,
                                entities=_entity_columns(config, manifest)))
    y_train, _ = _target(train, manifest.target, config.task, labels)
    kind = "logistic" if config.task == "classification" else "linear"
    # Fix wave 3 (KC5 §3.7): the boosted candidate reads integer-coded
    # categorical columns natively (code columns + categorical_feature) when
    # the encoder produced code maps and the config allows it; every other
    # candidate keeps the one-hot treatment from the same encoder state.
    if candidate == "lightgbm":
        native_flag = (bool(native) if native is not None
                       else _resolve_native(candidate, config, state))
    else:
        native_flag = False
    matrix = _matrix(train_set, state, config.sentinels, native=native_flag)
    if candidate == "lightgbm":
        model = _fit_boosting(matrix, y_train, config.task, manifest.seed, deadline,
                              **_boosting_params(config, labels),
                              categorical_feature=_categorical_feature(state, native_flag),
                              rounds=_LIGHTGBM_ROUNDS if rounds is None else rounds,
                              leaves=_LIGHTGBM_LEAVES if leaves is None else leaves)
    elif candidate == "linear_cv":
        model = _fit_ridge_cv(matrix, y_train, deadline)
    else:
        model = _fit(matrix, y_train, kind, deadline)
    return model, state


def _partition_predictions(rows, history, manifest, config, derived, model, state):
    transformed = _subset(rows, range(len(rows)), history, manifest, derived)
    # Native-categorical lightgbm models (KC5 §3.7) carry their code-column
    # stamp, so every caller — replay, monitor, predict — rebuilds the exact
    # matrix the model was fitted on without extra plumbing.
    return _predict(_matrix(transformed, state, config.sentinels,
                            native=bool(model.get("categorical"))), model)


def _naive_artifact(values, labels, test_count):
    """The naive constant artifact and its sealed-test predictions.

    Binary/regression: the mean, byte-identical to the pre-multiclass
    trainer. Multiclass (fix wave 3, KC5 §3.2/§3.4): the class-prior vector
    — the constant that scored 1.94485 sealed log loss on Otto's holdout,
    the honest floor the governed model must beat.
    """
    if len(labels) <= 2:
        value = float(np.mean(values))
        return {"kind": "constant", "value": value}, np.full(test_count, value)
    prior = np.bincount(np.asarray(values, dtype=np.int64), minlength=len(labels)) / len(values)
    return ({"kind": "constant", "value": [float(share) for share in prior]},
            np.tile(prior, (test_count, 1)))


def _prediction_payload(predicted):
    """Hash/JSON payload for a prediction array (1-D scores or 2-D class matrices)."""
    predicted = np.asarray(predicted)
    if predicted.ndim == 2:
        return [{"prediction": [float(value) for value in row]} for row in predicted]
    return [{"prediction": float(value)} for value in predicted]


def train_baseline(rows: list[dict], manifest: SplitManifest, config: TrainingConfig,
                   *, holdout_ledger: str | Path | None = None,
                   lineage: list | None = None) -> dict:
    """Fit CPU baselines with a sealed outer test partition.

    Fix wave 3 (KC5 §3.2 / KC4 §3.4 / KC5 §3.5+§3.7 / KC7 §2): ``task=
    "classification"`` now accepts 3+ observed classes (multiclass log-loss
    selection, class-prior naive, LightGBM softmax objective, logistic
    candidate reporting "unavailable_multiclass"); ``selection_metric``
    overrides the inner-selection metric ("auc"/"rmse"/"logloss" against
    the default brier/mae — KC4 measured both fixed defaults shipping the
    wrong model); ``boosting_objective`` switches the regression boosted
    candidate between L1 (default), L2 and tweedie (KC4 HHP: the fixed-L1
    GBM is structurally broken on zero-inflated targets); ``confirmed_
    features`` also overrides the identifier-policy domain rules at this
    intake, with the override recorded in the warnings channel (`check`'s
    exit-2 list is unchanged); and the embedded screen pre-work (harness
    payload + profiler + adversarial validation) is surfaced as
    ``prework_seconds`` with a starvation warning when it alone exceeded
    the budget (KC7 measured 718s of unbudgeted pre-work at budget=10).

    ``lineage`` (optional): the dataset's lineage entries (LineageEntry models,
    record dicts, or bare action-id strings) so the Wave 1 resampling
    provenance gate can require pre/post calibration evidence when a
    class-resampling action appears in the dataset's history.

    Wave 2, Item 1: label maturity. With ``config.maturation_window_days`` or
    ``config.label_available_time`` declared, rows whose labels cannot have
    matured by the snapshot as-of time are excluded from fitting and test
    scoring and named in the report ("immature-label rows excluded: N");
    without a declaration the check stays flag-only (firing when the banking
    harness's BNK-FIND-15 heuristic already flagged the pattern) and datasets
    without arrival-timestamp data keep today's silent behavior.
    """
    verify_split_manifest(manifest, rows)
    started = time.monotonic()
    deadline = started + config.budget_seconds
    if config.task != "regression" and config.boosting_objective != "regression_l1":
        # Fix wave 3 (KC4 HHP): the objective knob is a regression-pool
        # option; a classification config carrying it is confusion, fail
        # loudly before any fitting (the candidate itself would refuse it
        # too, but only after the harness/profiling pre-work has run).
        raise ValueError(
            f"boosting_objective {config.boosting_objective!r} is a regression-pool option; "
            "classification candidates keep their own binary/multiclass objectives"
        )
    if config.task == "regression" and config.rare_class_action != "fail":
        # Fix wave 5 (KC11 §3.5): the rare-class policy is a classification
        # option; a regression target has no classes to exclude or merge.
        # Loud before any pre-work, the same contract as the objective knob.
        raise ValueError(
            f"rare_class_action {config.rare_class_action!r} is a classification-pool option; "
            "regression targets have no classes to exclude or merge"
        )
    if config.task == "regression" and config.decision_rule != "argmax":
        # Fix wave 7 (KC13/KC14): the ordinal decode is a classification
        # option — a regression target has no class codes to decode. Loud
        # before any pre-work, the same contract as the other pool options.
        raise ValueError(
            f"decision_rule {config.decision_rule!r} is a classification option; "
            "regression predictions are values, not class codes to decode"
        )
    if config.task == "classification" and config.metric_alignment:
        # Fix wave 7 (KC14 Allstate/KC15 Rossmann): the metric-alignment
        # factors are regression corrections (median shift / variance
        # scaling / RMSPE shrinkage). Loud before any pre-work.
        raise ValueError(
            "metric_alignment is a regression option: the closed-form corrections "
            "(median shift, variance scaling, RMSPE shrinkage) adjust values, not "
            "probabilities (KC14/KC15 measured them on Allstate MAE and Rossmann RMSPE)"
        )
    train_positions = list(manifest.train_indices)
    test_positions = list(manifest.test_indices)
    train = [rows[index] for index in train_positions]
    test = [rows[index] for index in test_positions]
    # Fix wave 6 (R12 §4, wiring (3)): the split's test side, by presence —
    # the one place a studio caller knows the declared test partition's
    # schema. Fed through OrchestrationRequest.metadata into
    # profile.metadata["test_partition_columns"], the channel the train-only
    # screen reads (KC11 §3.3); computed from the RAW manifest membership so
    # the declaration is about the data, not the maturity/rare-class policy
    # filters below, and sorted for byte-identical replay.
    test_partition_columns = _partition_present_columns(test)
    # Wave 2, Item 1: label-maturity audit, exclusion mode. DECLARED metadata
    # (window / arrival column) acts before the inner split so fitting and test
    # scoring are restricted to matured rows; it needs no harness payload. The
    # flag-only heuristic path is computed after the fits instead (see below):
    # its extra harness pass must never starve the training budget, and a
    # flag-only finding never filters rows, so late computation is identical.
    maturity_block = None
    if config.maturation_window_days is not None or config.label_available_time is not None:
        maturity_block, immature_positions = _label_maturity_audit(rows, manifest, config, None)
        if immature_positions:
            # Exclusion mode (declared metadata only): drop the immature rows
            # from fitting AND from test scoring; the positions bookkeeping keeps
            # the label-review mapping aligned with the filtered partitions.
            kept_train = [(p, r) for p, r in zip(train_positions, train) if p not in immature_positions]
            train_positions = [p for p, _ in kept_train]
            train = [r for _, r in kept_train]
            kept_test = [(p, r) for p, r in zip(test_positions, test) if p not in immature_positions]
            test_positions = [p for p, _ in kept_test]
            test = [r for _, r in kept_test]
    # Fix wave 5 (KC11 §3.5): the declared rare-class policy acts before the
    # inner split so fitting, inner validation, the final refit and test
    # scoring all see the same label vocabulary; "fail" (the default) is a
    # no-op and the hard gate downstream stays byte-identical. The position
    # bookkeeping drops alongside the rows, the label-maturity pattern.
    rare_class_block = None
    if config.rare_class_action != "fail":
        rare_class_block, rare_dropped_labels = _rare_class_plan(train, test, config, manifest)
        if rare_dropped_labels:
            kept_train = [(p, r) for p, r in zip(train_positions, train)
                          if _observed_class_label(r, manifest.target) not in rare_dropped_labels]
            train_positions = [p for p, _ in kept_train]
            train = [r for _, r in kept_train]
            kept_test = [(p, r) for p, r in zip(test_positions, test)
                         if _observed_class_label(r, manifest.target) not in rare_dropped_labels]
            test_positions = [p for p, _ in kept_test]
            test = [r for _, r in kept_test]
        elif rare_class_block["status"] == "merged":
            # A merge that cleared the threshold keeps every rare row,
            # relabeled copy-on-write into the __OTHER__ bucket.
            train = _relabel_rare_classes(train, manifest.target, rare_class_block["rare_classes"])
            test = _relabel_rare_classes(test, manifest.target, rare_class_block["rare_classes"])
    inner, fit, validation = _inner_split(train, manifest)
    industry, prohibited, payload = _domain_exclusions(
        fit, config, manifest, return_payload=True, test_partition_columns=test_partition_columns)
    # Fix wave 3 (KC5 §3.5): which confirmed_features actually overrode an
    # identifier-policy domain rule at this intake (reported below; `check`'s
    # exit-2 list is untouched — this is the trainer's intake, not the gate).
    policy_overrides = confirmed_policy_overrides(payload, config.confirmed_features)
    # Wave 1, Item 2 + competition fix wave 1: one profile pass over the
    # training partition feeds the in-loop target-encoding fingerprint AND the
    # identifier-key screen (KC1 A4: the trainer used 'Id' as a feature).
    train_profile = _train_partition_profile(train, manifest)
    prohibited |= _train_partition_te_exclusions(train_profile, train, config)
    _validate_features(manifest, config, prohibited)
    # Competition fix wave 1 (KC1 A4): profiler-identifier row keys leave the
    # feature matrix by default — excluded, not an error — with a named report
    # note and the confirmed_features escape hatch for keys that genuinely
    # carry prediction-time signal. The effective feature list is recorded in
    # the report's config, so verify_training_run replays it exactly.
    identifier_excluded = _profiler_identifier_features(train_profile, config)
    if identifier_excluded:
        config = config.model_copy(update={
            "features": [name for name in config.features if name not in set(identifier_excluded)]
        })
        if not config.features:
            raise ValueError(
                "every requested feature is a profiler-identifier row key (unique keys carry no "
                "generalizable signal; KC1 A4) — confirm the ones that truly exist at prediction "
                "time via confirmed_features or request real features"
            )
    # Wave 1, Item 1: informational adversarial validation of the partitions.
    adversarial = _adversarial_validation(train, test, manifest)
    # Wave 1, Item 3: provenance-based resampling calibration gate.
    resampling_actions = _resampling_lineage_actions(lineage)
    resampling = {"actions": resampling_actions, "calibration_comparison": None, "status": "not_resampled"}
    if resampling_actions:
        if config.resampling_calibration_ab is None:
            resampling["status"] = "comparison_required"
        else:
            resampling["status"] = "evidence_attached"
            resampling["calibration_comparison"] = config.resampling_calibration_ab.model_dump(mode="json")
    y_fit, labels = _target(fit, manifest.target, config.task)
    y_valid, _ = _target(validation, manifest.target, config.task, labels)
    # Fix wave 3 (KC5 §3.2): k>2 observed classes switch the pool to the
    # multiclass path (log-loss selection, class-prior naive baseline); the
    # binary branch below stays byte-identical for two classes.
    multiclass = config.task == "classification" and len(labels) > 2
    scoring_task = "multiclass" if multiclass else config.task
    metric = _resolve_selection_metric(config, labels)
    if multiclass:
        prior = np.bincount(y_fit, minlength=len(labels)) / len(y_fit)
        baseline_score = scores(y_valid, np.tile(prior, (len(y_valid), 1)), scoring_task)
    else:
        baseline = float(np.mean(y_fit))
        baseline_score = scores(y_valid, np.full(len(y_valid), baseline), scoring_task)
    results = [{"candidate": "naive", "status": "completed", "scores": baseline_score}]
    selected, best = "naive", baseline_score.get(metric)
    archives = {}
    variants = {"linear": []}
    if config.task == "regression":
        # Competition fix wave 1 (KC1): a regularized linear solver joins the
        # DEFAULT regression pool. The gradient-descent candidate stays in the
        # pool — it is the numpy-only path for the minimal environment and the
        # honest competition baseline — but the pool can now fit log-target
        # and heavy-tail regressions the fixed-iteration solver could not
        # (KC1: GD validation MAE 0.41279 vs naive 0.32268 on
        # log(SalePrice) -> constant fallback; linear_cv measured 0.17649
        # sealed log-RMSE on the same split where the fallback scored 0.4242).
        variants["linear_cv"] = []
    if config.derived:
        variants["derived"] = config.derived
    if config.discover and (proposals := _propose_features(fit, manifest, config)):
        variants["discovered"] = proposals
    if config.boosting:
        try:
            import lightgbm  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name != "lightgbm":
                raise
            raise ValueError("boosting requires the optional AgentML Studio boosting dependency") from exc
        # Fix wave 5 (KC11 §3.5, "config.derived + multiclass = HARD CRASH"):
        # on the k>2 path the boosted candidate is the only learner that can
        # carry the operator's declared derived features (the gradient-descent
        # logistic candidate reports unavailable_multiclass below), so the
        # derived specs route through it — the multiclass-aware plumbing
        # KC11's gap list priced. Binary/regression runs keep the boosted
        # candidate on raw features, byte-identical.
        variants["lightgbm"] = config.derived if multiclass else []
    # Fix wave 3 (KC7 §2): surface the embedded screen pre-work (harness
    # payload + profiler + adversarial validation) that ran before the first
    # candidate fit. The candidate deadline has covered this wall time all
    # along (deadline = run start + budget), but the report never said so —
    # KC7 measured 718s of unbudgeted pre-work at budget_seconds=10 with the
    # starvation warning arriving only after the candidates had also starved.
    prework_seconds = time.monotonic() - started
    # Fix wave 7: the per-candidate inner-fit wall seconds (the refit budget
    # planner's cost model) and the categorical arbitration verdicts.
    fit_seconds: dict[str, float] = {}
    categorical_verdicts: dict[str, bool] = {}
    for name, features in variants.items():
        if multiclass and name in ("linear", "derived", "discovered"):
            # Fix wave 3 (KC5 §3.2): the binary logistic candidate has no
            # k>2 analogue; report it honestly instead of failing the run.
            # Fix wave 5 (KC11 §3.5): the derived and discovered candidates
            # ride the SAME gradient-descent logistic learner, so k>2 labels
            # used to reach the multiclass scorer with 1-D sigmoid
            # predictions and die on the (n, k) probability-matrix contract
            # (IndexError trainer.py:1542→587 — the config.derived+
            # multiclass hard crash). They report unavailable_multiclass
            # exactly like linear; the k>2-capable path (the boosted
            # candidate, which carries config.derived) is where the derived
            # columns get built.
            results.append({"candidate": name, "status": "unavailable_multiclass"})
            continue
        try:
            candidate_started = time.monotonic()
            if (name == "lightgbm" and config.native_categorical
                    and config.categorical_strategy == "auto"):
                # Fix wave 7 (KC14 Porto): the auto strategy arbitrates the
                # categorical path on the inner split — both code-column
                # paths fit, the better inner metric wins (deterministic,
                # validation-only), and the verdict rides to the final refit.
                arbitration, model, state, predictions, metrics = _fit_arbitrated_categorical(
                    fit, validation, y_valid, manifest, config, features, labels,
                    deadline, metric, scoring_task)
                if arbitration is not None:
                    categorical_verdicts[name] = arbitration["winner"] == "native"
            else:
                arbitration = None
                model, state = _fit_model(fit, manifest, config, features, labels, deadline, name)
                predictions = _partition_predictions(validation, fit, manifest, config, features, model, state)
                metrics = scores(y_valid, predictions, scoring_task)
            fit_seconds[name] = time.monotonic() - candidate_started
        except TimeoutError:
            results.append({"candidate": name, "status": "timed_out"})
            continue
        except ModuleNotFoundError as exc:
            # linear_cv in the minimal environment: scikit-learn is optional,
            # so the candidate reports unavailable instead of failing the run;
            # the numpy-only gradient-descent candidate still competes.
            if exc.name not in ("sklearn", "scikit-learn"):
                raise
            results.append({"candidate": name, "status": "unavailable"})
            continue
        entry = {"candidate": name, "status": "completed", "scores": metrics,
                 "features": [feature.model_dump() for feature in features]}
        if arbitration is not None:
            # Fix wave 7 (KC14): which path won and why, recorded per
            # candidate in the report's validation table.
            entry["categorical_arbitration"] = arbitration
        results.append(entry)
        archives[name] = (model, state, predictions)
        candidate_score = metrics.get(metric)
        if _selection_improves(candidate_score, best, metric):
            selected, best = name, candidate_score

    report_state = {}
    fallback_warning = None
    # Fix wave 7 disclosures: the ordinal decode, the metric alignment and
    # the budget-scaled refit all live between the fit and the sealed score.
    decoded = None
    decode_block = None
    alignment_report = None
    refit_report = None
    refit_warning = None
    if selected == "naive":
        y_train, _ = _target(train, manifest.target, config.task, labels)
        report_state, predicted = _naive_artifact(y_train, labels, len(test))
    else:
        derived = variants[selected]
        # Fix wave 7 (KC14 CTP/KC12): plan the LightGBM final refit against
        # the remaining budget — scaled rounds/leaves on large matrices, or
        # the inner-fit model when even the scaled refit cannot fit. The
        # plan's cell count reads the INNER state's matrix width (the
        # refit's own encoder differs only in category fills, never in the
        # plan tier); deterministic, disclosed, replayed from the artifact.
        refit_native = None
        refit_plan = None
        if selected == "lightgbm":
            refit_native = categorical_verdicts.get(selected)
            if refit_native is None:
                refit_native = _resolve_native(selected, config, archives[selected][1])
            refit_plan = _plan_boost_refit(
                len(train), len(fit), fit_seconds.get(selected, 0.0),
                _matrix_width(archives[selected][1], refit_native), refit_native, deadline)
        try:
            if refit_plan is not None and refit_plan["mode"] == "inner_fit_fallback":
                # The scaled refit was estimated to exceed the remaining
                # budget: ship the already-fitted inner model (KC14 CTP:
                # "structurally unrunnable — prework 1197s + refit exceeds
                # 3600s max"), disclosed below and replayed by
                # verify_training_run from the recorded mode.
                model, state = archives[selected][0], archives[selected][1]
            else:
                model, state = _fit_model(train, manifest, config, derived, labels, deadline,
                                           selected, native=refit_native,
                                           rounds=(refit_plan or {}).get("rounds"),
                                           leaves=(refit_plan or {}).get("leaves"))
            predicted = _partition_predictions(test, train, manifest, config, derived, model, state)
            if multiclass and config.decision_rule != "argmax":
                # Fix wave 7 (KC13/KC14 Prudential): the ordinal decode.
                # Thresholds are fit on the SELECTED candidate's
                # INNER-VALIDATION predictions — out-of-sample, the same
                # rows the pool's selection reads — and recorded in the
                # artifact for exact replay. The naive-selected constant
                # never reaches here (decode of a constant prior is the
                # prior's argmax class either way).
                rule = config.decision_rule
                thresholds = (None if rule == "round_expected"
                             else _fit_qwk_thresholds(archives[selected][2], y_valid, len(labels)))
                decode_block = {"rule": rule, "thresholds": thresholds}
                decoded = _decode_probabilities(predicted, rule, thresholds)
            if config.metric_alignment and config.task == "regression":
                # Fix wave 7 (KC14 Allstate/KC15 Rossmann): the metric-
                # optimal scalar correction, fit on the inner-validation
                # predictions and applied to the sealed-test predictions.
                alignment = _fit_metric_alignment(archives[selected][2], y_valid, metric)
                if alignment is not None:
                    selected_entry = next((entry for entry in results
                                           if entry.get("candidate") == selected
                                           and entry.get("status") == "completed"), None)
                    inner_before = ((selected_entry or {}).get("scores") or {}).get(metric)
                    aligned_inner = _apply_metric_alignment(archives[selected][2], alignment)
                    inner_after = scores(y_valid, aligned_inner, scoring_task).get(metric)
                    predicted = _apply_metric_alignment(predicted, alignment)
                    alignment_report = {"metric": metric, "inner_before": inner_before,
                                        "inner_after": inner_after, **alignment}
            report_state = {"model": model, "encoder": state, "derived": [item.model_dump() for item in derived]}
            if decode_block is not None:
                report_state["decode"] = decode_block
            if alignment_report is not None:
                report_state["alignment"] = {"metric": metric, **alignment}
            if refit_plan is not None and (refit_plan["mode"] != "full"
                                           or (refit_plan["rounds"], refit_plan["leaves"])
                                           != (_LIGHTGBM_ROUNDS, _LIGHTGBM_LEAVES)):
                # The artifact carries the REPLAY data: the scaled params the
                # refit actually ran (mode "full"), or just the fallback mode
                # (the shipped model is the archived inner fit — pinned
                # candidate params, replayed from the inner-train rows). The
                # report block below carries the full plan disclosure.
                report_state["refit"] = ({"mode": "inner_fit_fallback"}
                                         if refit_plan["mode"] == "inner_fit_fallback"
                                         else {"mode": "full", "rounds": refit_plan["rounds"],
                                               "leaves": refit_plan["leaves"]})
                refit_report = {"mode": refit_plan["mode"], "rounds": refit_plan["rounds"],
                                "leaves": refit_plan["leaves"],
                                "estimated_cells": refit_plan["cells"]}
                if refit_plan["mode"] == "inner_fit_fallback":
                    refit_report["estimated_seconds"] = refit_plan.get("estimated_seconds")
        except TimeoutError:
            results.append({"candidate": selected, "status": "final_refit_timed_out"})
            fallback_warning = (f"the selected {selected!r} model timed out on its final refit, so the test "
                                "scores are for a constant (naive) prediction; raise budget_seconds")
            selected = "naive"
            y_train, _ = _target(train, manifest.target, config.task, labels)
            report_state, predicted = _naive_artifact(y_train, labels, len(test))
        if refit_report is not None:
            # Fix wave 7 disclosure (KC14 CTP/KC12) — loud, never silent:
            # the structurally-unrunnable refit is exactly the case KC14
            # measured shipping a constant with only a warning to show.
            if refit_report["mode"] == "inner_fit_fallback":
                refit_warning = (
                    f"budget-scaled LightGBM refit skipped: the scaled refit "
                    f"({refit_report['rounds']} rounds, {refit_report['leaves']} leaves on "
                    f"~{refit_report['estimated_cells']:,} matrix cells) was estimated to exceed the "
                    f"remaining budget, so the run ships the INNER-FIT model instead — fitted on the "
                    f"inner-train partition, not the full training partition (KC14 CTP: 200k×202 was "
                    f"structurally unrunnable at full params — prework 1197s + refit exceeded the 3600s "
                    f"max; KC12: the encoder tax is still ~30×); raise budget_seconds to refit at full size"
                )
            else:
                tier = (_REFIT_SCALE_DEEP_CELLS if refit_report["rounds"] == 20
                        else _REFIT_SCALE_CELLS)
                refit_warning = (
                    f"budget-scaled LightGBM refit: ~{refit_report['estimated_cells']:,} matrix cells "
                    f"exceed the {tier:,} cell tier, so the final refit ran {refit_report['rounds']} rounds / "
                    f"{refit_report['leaves']} leaves instead of 120/31 (KC14 CTP: 200k×202 was "
                    f"structurally unrunnable at full params; KC12: 500k×469 completed at 120/31 only "
                    f"under a 3600s budget) — deterministic, disclosed, replayed from the artifact"
                )

    label_review = []
    review_reference = []
    reviewed_scope = 0
    if config.task == "classification" and "linear" in archives:
        predictions = archives["linear"][2]
        class_support = Counter(y_valid)
        eligible = []
        for index, observed, predicted_label in zip(inner.test_indices, y_valid, predictions):
            position = train_positions[index]
            eligible.append(position)
            confidence = float(predicted_label if observed else 1 - predicted_label)
            if confidence < .25 and class_support[observed] >= config.min_group:
                label_review.append({
                    "row_index": position, "observed_label_probability": confidence,
                    "out_of_sample_partition": inner.test_hash, "observed_class_support": class_support[observed],
                })
        label_review.sort(key=lambda item: item["observed_label_probability"])
        label_review = label_review[:config.label_review_limit]
        reviewed_scope = len(eligible)
        generator = np.random.default_rng(manifest.seed % 2**64)
        review_reference = generator.choice(eligible, len(label_review), replace=False).tolist()
    actual, _ = _target(test, manifest.target, config.task, labels)
    # Holdout metering: scoring the sealed test partition is a consultation of
    # untouched evidence; each completed training run records exactly one.
    consultations = record_consultation(manifest.manifest_hash, TRAIN_FINAL_SCORING, path=holdout_ledger)
    reasons = consultation_reasons(manifest.manifest_hash, path=holdout_ledger)
    split_warn = split_warnings(manifest)
    # Fix wave 2 (KC3 §3.4; R10 §4 bug 3 / §6 item 2): budget starvation
    # must be loud. A candidate that hits the budget already reports
    # "timed_out" per-candidate, but before this the headline selection
    # degraded silently — KC3 measured the default budget_seconds=10
    # starving 'linear' on wide data so the naive constant won at AUC 0.500
    # with ZERO warnings in the report headline (R10's 2,000x220 replica:
    # 'linear' timed_out, naive selected, wall clock 3.6x the budget).
    # The warning names the starved candidate(s) and the budget; it never
    # blocks and never auto-raises the budget — raising it is the operator's
    # choice. The naive fallback can never starve (it is a constant), and
    # the final-refit timeout keeps its own dedicated fallback_warning.
    timed_out_candidates = [
        entry["candidate"]
        for entry in results
        if entry.get("candidate") != "naive" and entry.get("status") == "timed_out"
    ]
    starvation_warning = None
    if timed_out_candidates:
        starvation_warning = (
            f"candidate(s) timed out at budget_seconds={config.budget_seconds:g} "
            f"({', '.join(timed_out_candidates)}) — the selected model may be a budget "
            "artifact; raise budget_seconds or reduce features"
        )
    # Fix wave 5 (KC11 §3.5, "13.72-vs-2.66 shipped silently"): a multiclass
    # candidate whose INNER logloss loses to the class-prior constant is a
    # stability failure the pool's selection already refuses — it must not
    # also pass silently. The warning names the candidate, the prior
    # comparison and the max_delta_step remedy; it never blocks. A healthy
    # multiclass run (every completed candidate beating its prior) stays
    # silent.
    multiclass_warnings: list[str] = []
    if multiclass:
        naive_inner = baseline_score.get("logloss")
        for entry in results:
            if entry.get("candidate") == "naive" or entry.get("status") != "completed":
                continue
            candidate_inner = (entry.get("scores") or {}).get("logloss")
            if naive_inner is not None and candidate_inner is not None and candidate_inner > naive_inner:
                multiclass_warnings.append(
                    f"multiclass candidate {entry['candidate']!r} diverged: inner logloss "
                    f"{candidate_inner:.5f} is worse than the class-prior constant's {naive_inner:.5f} — "
                    "the pool's selection already refused it, but it must not pass silently (KC11: the "
                    "SF-Crime LightGBM's train loss rose 2.73→13.34 with inner 13.72 vs the prior's "
                    "2.66, and the prior shipped sealed at 2.68190 with ZERO warnings; no multiclass "
                    "calibration guard) — the multiclass LightGBM carries max_delta_step=0.9 by default "
                    "(KC11 §3.5: the top-ranker kernel's own value — inner 2.484, sealed 2.43354 = "
                    "top-19% of the captured LB with it), so a candidate still losing to its own prior "
                    "signals deeper instability; never a block"
                )
        if selected == "naive" and not any(
            entry.get("candidate") != "naive" and entry.get("status") == "completed"
            for entry in results
        ):
            # Fix wave 5 (KC10 Part 1, missed #1): default-config multiclass
            # silently ships the class prior — boosting unset left naive the
            # only working candidate and 1.95464 shipped with ZERO warnings
            # after 110.6s of pre-work (the starvation-pattern trap). The
            # k>2 labels make every linear-family candidate report
            # unavailable_multiclass, so without the boosted candidate the
            # pool has no learner that can fit them; say so, never block.
            multiclass_warnings.append(
                "multiclass pool degenerated to the class prior — set boosting: true or raise budget "
                "(KC10: boosting unset on the 9-class Otto mirror shipped 1.95464 with zero warnings "
                "after 110.6s of pre-work — the starvation-pattern trap); the k>2 labels leave the "
                "linear-family candidates unavailable_multiclass, so without the boosted candidate the "
                "pool has no learner that can fit this target"
            )
    report_warnings = [
        *split_warn,
        *([fallback_warning] if fallback_warning else []),
        *([starvation_warning] if starvation_warning else []),
        *multiclass_warnings,
        # Fix wave 7 (KC14 CTP/KC12): the budget-scaled refit disclosure —
        # the structurally-unrunnable case must never pass silently.
        *([refit_warning] if refit_warning else []),
    ]
    if prework_seconds > config.budget_seconds:
        # Fix wave 3 (KC7 §2/§5.3): the embedded screens (harness payload,
        # profiler pass, adversarial validation) run unbudgeted — they cannot
        # time out, and KC7 measured 718s of them at budget_seconds=10 (the
        # whole default-10 run bill, with the candidates starved behind it).
        # Honesty, not intervention: name the pre-work and its wall time so
        # the budget line item is visible BEFORE the candidates' own warning.
        report_warnings.append(
            f"embedded screen pre-work (harness payload + profiler + adversarial validation) ran "
            f"{prework_seconds:.1f}s before the first candidate fit — more than "
            f"budget_seconds={config.budget_seconds:g} (KC7: the default-10 run billed 718s of unbudgeted "
            "pre-work); the budget gates candidate fits only, and the pre-work has already eaten it — "
            "raise budget_seconds or reduce features"
        )
    if identifier_excluded:
        # Competition fix wave 1 (KC1 A4): the trainer previously used the
        # profiler's identifier keys as features with no flag and exit 0;
        # the exclusion is by default, never an error, and the escape hatch
        # is recorded so the operator knows how to override it.
        report_warnings.append(
            f"profiler-identifier column(s) {identifier_excluded} excluded from the feature matrix by default "
            "(unique row keys carry no generalizable signal; KC1 A4 measured the trainer silently using 'Id' "
            "as a feature) — list them under confirmed_features if a key genuinely exists at prediction time"
        )
    label_maturity_report = None
    if maturity_block is None and manifest.time_column is not None:
        # Wave 2, Item 1(d): flag-only heuristic path. The banking harness's
        # BNK-FIND-15 verdict (origination/disbursement-date + observation-window
        # tokens) supplies the provisional recommended window; the flag names
        # rows but never filters them, so computing it after the fits cannot
        # change any score - it only keeps the extra harness pass from eating
        # the model-fitting budget (a timed-out candidate would make results
        # load-dependent, breaking replay determinism).
        hint = _banking_maturity_hint(harness_payload(manifest.dataset, train, manifest.target))
        maturity_block, _ = _label_maturity_audit(rows, manifest, config, hint)
    if maturity_block is not None:
        # The named immature-label finding: "immature-label rows excluded/flagged:
        # N" (Wave 2, Item 1), surfaced in the warnings channel and stored as a
        # structured block for audit/replay.
        if maturity_block["warning"]:
            report_warnings.append(maturity_block["warning"])
        label_maturity_report = {key: value for key, value in maturity_block.items() if key != "warning"}
    rare_class_report = None
    if rare_class_block is not None:
        # Fix wave 5 (KC11 §3.5): the declared rare-class policy's disclosed
        # note and structured block — same channel and shape contract as the
        # label-maturity finding. The default "fail" action never lands here
        # (the plan is a no-op), so default runs stay byte-identical.
        if rare_class_block["warning"]:
            report_warnings.append(rare_class_block["warning"])
        rare_class_report = {key: value for key, value in rare_class_block.items() if key != "warning"}
    if resampling["status"] == "comparison_required":
        # Wave 1, Item 3: resampling in provenance without the pre/post
        # calibration comparison. A warning finding, never a block: the
        # requirement is the comparison, and the replayable trainer can
        # produce both arms (scores() reports Brier + calibration
        # slope/intercept per arm).
        report_warnings.append(
            f"lineage records class-resampling action(s) {resampling['actions']}: resampling shows no "
            f"AUROC gain and damages calibration (intercept <= -4.5 at 1% prevalence; Elor 2022, "
            f"JAMIA; van den Goorbergh 2022; Blagus & Lusa 2013) — attach the pre/post comparison "
            f"(config.resampling_calibration_ab: Brier + calibration slope/intercept for the resampled "
            f"pipeline vs the un-resampled baseline) before trusting thresholds"
        )
    if adversarial["status"] == "entity_shift":
        # Near-1.0 separation is the one adversarial outcome worth surfacing in
        # the warnings channel: the top separating features are leak suspects
        # (IEEE-CIS client turnover; Jost's TransactionDT). The drift tiers
        # stay informational-only inside the adversarial_validation block.
        report_warnings.append(adversarial["note"])
    repeat_count = reasons.get(TRAIN_FINAL_SCORING, 0)
    if repeat_count > 1:
        # Selection-after-score: earlier final scorings of this manifest were
        # visible before this fit. Verification/monitor consults never draw this.
        report_warnings.append(
            f"the sealed test partition has now been scored {consultations} times for this "
            f"manifest (train_final_scoring={repeat_count}): models were fitted again after "
            f"earlier test scores were visible — treat the first run's test estimate as the "
            f"unbiased one"
        )
    subgroup = []
    if config.group_report:
        if config.group_report not in manifest.columns:
            raise ValueError("subgroup column is absent")
        groups = defaultdict(list)
        for index, row in enumerate(test):
            groups[str(row.get(config.group_report))].append(index)
        for key, indices in sorted(groups.items()):
            if len(indices) >= config.min_group:
                subgroup.append({"group": key, "support": len(indices),
                                 "scores": scores(actual[indices], predicted[indices], scoring_task,
                                                  decoded=(None if decoded is None else decoded[indices]))})
        suppressed = sum(len(indices) < config.min_group for indices in groups.values())
    else:
        suppressed = 0
    if policy_overrides:
        # Fix wave 3 (KC5 §3.5): the escape hatch now works for identifier-
        # policy blocks — and the report says so, with the reason the policy
        # would have given (KC5: "the trainer cannot use MGR_ID — and the
        # error's own remedy doesn't work").
        report_warnings.append(
            f"confirmed_features overrode identifier-policy exclusion(s) {sorted(policy_overrides)} at the "
            f"trainer's intake — the operator asserts these columns exist at prediction time "
            f"(KC5 §3.5 measured the MGR_ID escape hint not lifting the refusal); the blocked reasons were: "
            + "; ".join(f"{column}: {reason}" for column, reason in sorted(policy_overrides.items()))
            + " — `check`'s exit-2 policy list is unchanged; this is the trainer's intake, not the gate"
        )
    return {
        "dataset": manifest.dataset, "version": manifest.version, "industry": industry, "numpy": np.__version__,
        "dependencies": _dependency_versions(),
        "manifest_hash": manifest.manifest_hash, "train_hash": manifest.train_hash, "test_hash": manifest.test_hash,
        "validation_manifest": inner.model_dump(mode="json"), "config": config.model_dump(mode="json"),
        "selected": selected, "selection_metric": metric, "validation": results, "artifact": report_state,
        "classes": labels, "label_review": label_review, "label_review_scope": "inner validation rows",
        "label_review_eligible": reviewed_scope, "random_review_reference": review_reference,
        # Fix wave 3 (KC7 §2): the embedded screen pre-work is now visible in
        # the report; the budget has always covered it via the candidate
        # deadline, but the wall-clock line item was previously invisible.
        "prework_seconds": prework_seconds,
        "test": {"support": len(test), "scores": scores(actual, predicted, scoring_task, decoded=decoded),
                 "subgroups": subgroup,
                 "suppressed_groups": suppressed, "predictions": predicted.tolist(),
                 "prediction_hash": content_hash(_prediction_payload(predicted), ["prediction"])},
        "test_consultations": consultations,
        "test_consultation_reasons": reasons,
        "split_warnings": split_warn,
        "adversarial_validation": adversarial,
        "resampling_provenance": resampling,
        "label_maturity": label_maturity_report,
        # Fix wave 5 (KC11 §3.5): the declared rare-class policy's disclosed
        # block (None on the default "fail" action — byte-identical reports).
        "rare_class_policy": rare_class_report,
        # Fix wave 7 disclosures (None on every default path — byte-identical
        # reports): the ordinal decode (thresholds recorded in the artifact),
        # the metric alignment (KC14/KC15 — the two cheapest large wins) and
        # the budget-scaled refit (KC14 CTP/KC12).
        "decision_rule_report": decode_block,
        "metric_alignment": alignment_report,
        "refit": refit_report,
        "warnings": report_warnings,
        "seconds": time.monotonic()-started,
    }



def predict_with_report(report: dict, rows: list[dict], history: list[dict] = ()) -> list[float]:
    """Score new rows with the model recorded in a train_baseline report (no target needed).

    Classification returns positive-class probabilities, regression returns values;
    a multiclass report (fix wave 3, KC5 §3.2) returns each row's class
    probability vector, ordered like the report's ``classes`` list.
    ``history`` (the training rows) is only needed when the model uses derived temporal features.
    """
    artifact = report["artifact"]
    if artifact.get("kind") == "constant":
        value = artifact["value"]
        if isinstance(value, list):
            return [[float(share) for share in value] for _ in rows]
        return [float(value)] * len(rows)
    config = TrainingConfig.model_validate(report["config"])
    manifest = SplitManifest.model_validate(report["validation_manifest"])
    derived = [Feature.model_validate(feature) for feature in artifact["derived"]]
    if derived and not history:
        raise ValueError("this model uses derived features; pass the training rows as history")
    missing = set(config.features) - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"rows are missing model features: {sorted(missing)}")
    predicted = np.asarray(_partition_predictions(list(rows), list(history), manifest, config, derived,
                                                   artifact["model"], artifact["encoder"]))
    if predicted.ndim == 2:
        return [[float(value) for value in row] for row in predicted]
    # Fix wave 7 (KC14 Allstate/KC15 Rossmann): the recorded metric
    # alignment is part of the deployed model's output contract — the sealed
    # test predictions were aligned, so new rows are too (the artifact
    # records the exact factor/shift; regression-only by construction).
    predicted = _apply_metric_alignment(predicted, artifact.get("alignment"))
    return [float(value) for value in predicted]


def verify_training_run(rows, manifest: SplitManifest, report: dict,
                        *, holdout_ledger: str | Path | None = None,
                        meter_replay: bool = True) -> list[str]:
    """Recalculate model predictions and aggregate metrics from the recorded artifacts.

    Returns environment warnings (never failures): a replay under different
    direct-dependency versions than the recorded stamp is reported so the
    reader knows the numbers may drift, while the deterministic re-derivation
    itself still decides verification. ``meter_replay=False`` lets the monitor
    entry point log its own single consult for the whole comparison instead of
    double-counting its internal replay.
    """
    verify_split_manifest(manifest, rows)
    if (report.get("manifest_hash"), report.get("train_hash"), report.get("test_hash")) != (
        manifest.manifest_hash, manifest.train_hash, manifest.test_hash,
    ):
        raise ValueError("training run does not match the supplied manifest")
    config = TrainingConfig.model_validate(report["config"])
    training = [rows[index] for index in manifest.train_indices]
    test = [rows[index] for index in manifest.test_indices]
    # Wave 2, Item 1: replay the label-maturity exclusion. Only a DECLARED
    # window/arrival column ever excluded rows (the heuristic path is
    # flag-only), so the replay needs no harness payload — the recorded config
    # reproduces the filter deterministically.
    _, immature_positions = _label_maturity_audit(rows, manifest, config, None)
    if immature_positions:
        training = [row for index, row in zip(manifest.train_indices, training) if index not in immature_positions]
        test = [row for index, row in zip(manifest.test_indices, test) if index not in immature_positions]
    # Fix wave 5 (KC11 §3.5): replay the declared rare-class policy the same
    # way — the recorded config reproduces the drop/merge deterministically,
    # so the refit and the re-scored partitions match the recorded run.
    if config.rare_class_action != "fail":
        rare_block, rare_dropped = _rare_class_plan(training, test, config, manifest)
        if rare_dropped:
            training = [row for row in training
                        if _observed_class_label(row, manifest.target) not in rare_dropped]
            test = [row for row in test
                    if _observed_class_label(row, manifest.target) not in rare_dropped]
        elif rare_block["status"] == "merged":
            training = _relabel_rare_classes(training, manifest.target, rare_block["rare_classes"])
            test = _relabel_rare_classes(test, manifest.target, rare_block["rare_classes"])
    inner = SplitManifest.model_validate(report["validation_manifest"])
    verify_split_manifest(inner, training, dataset=manifest.dataset, version=manifest.version)
    # Holdout metering: identities all agree, so the replay below will re-score
    # the sealed test partition — that is the consult being recorded.
    if meter_replay:
        record_consultation(manifest.manifest_hash, VERIFY_REPLAY, path=holdout_ledger)
    _, labels = _target(training, manifest.target, config.task, report["classes"])
    actual, _ = _target(test, manifest.target, config.task, labels)
    # Fix wave 3 (KC5 §3.2): the label count decides the scoring path, so a
    # multiclass report replays through the same multiclass scores.
    scoring_task = "multiclass" if len(labels) > 2 else config.task
    artifact = report["artifact"]
    decoded = None
    if artifact.get("kind") == "constant":
        expected, _ = _target(training, manifest.target, config.task, labels)
        replayed_state, predicted = _naive_artifact(expected, labels, len(test))
        if artifact != replayed_state:
            raise ValueError("baseline disagrees with training labels")
    else:
        derived = [Feature.model_validate(feature) for feature in artifact["derived"]]
        selected = report["selected"]
        if selected == "lightgbm" and not config.boosting:
            raise ValueError("training configuration did not enable LightGBM")
        # Fix wave 7 (KC14 Porto): replay the categorical verdict from the
        # model's own native stamp — the booster text binds it (a flipped
        # stamp rebuilds a different matrix and cannot reproduce the
        # recorded model), and pre-wave-7 reports replay through the same
        # rule they were fitted under.
        native = bool(artifact["model"].get("categorical")) if selected == "lightgbm" else None
        refit_info = artifact.get("refit") or {}
        if refit_info.get("mode") == "inner_fit_fallback":
            # Fix wave 7 (KC14 CTP/KC12): the budget fallback replay — the
            # shipped model is the archived INNER fit, so the refit runs on
            # the inner-train rows (the exact partition that produced it,
            # rebuilt from the recorded inner manifest) at the pinned
            # candidate params. Decision-free replay: the load-dependent
            # plan is not recomputed, only its recorded outcome.
            fit_rows = [training[index] for index in inner.train_indices]
            expected, fitted = _fit_model(fit_rows, manifest, config, derived, labels,
                                          math.inf, selected, native=native)
        else:
            expected, fitted = _fit_model(training, manifest, config, derived, labels, math.inf,
                                          selected, native=native,
                                          rounds=refit_info.get("rounds"),
                                          leaves=refit_info.get("leaves"))
        if artifact["encoder"] != fitted or artifact["model"] != expected:
            raise ValueError("fitted model or encoder disagrees with training partition")
        predicted = _partition_predictions(test, training, manifest, config, derived, expected, fitted)
        # Fix wave 7 (KC14/KC15): replay the recorded metric alignment
        # exactly — the recorded factor/shift applied to the replayed
        # predictions must reproduce the recorded aligned scores.
        predicted = _apply_metric_alignment(predicted, artifact.get("alignment"))
        # Fix wave 7 (KC13/KC14): replay the recorded decode exactly — the
        # recorded thresholds applied to the replayed probabilities must
        # reproduce the recorded QWK/accuracy.
        decode_info = artifact.get("decode")
        if decode_info is not None:
            decoded = _decode_probabilities(predicted, decode_info["rule"], decode_info["thresholds"])
    prediction_hash = content_hash(_prediction_payload(predicted), ["prediction"])
    current_scores = scores(actual, predicted, scoring_task, decoded=decoded)
    recorded_scores = report["test"]["scores"]
    # Reports written before additive score keys (pr_auc, ...) carry fewer
    # metrics; every RECORDED metric must still match exactly. The recorded
    # scores are a derived consistency check on top of the prediction hash and
    # the array equality, so accepting the older, shorter dictionaries does
    # not weaken tamper detection.
    if (prediction_hash != report["test"]["prediction_hash"] or
            not np.array_equal(predicted, report["test"]["predictions"]) or
            any(current_scores.get(key) != value for key, value in recorded_scores.items())):
        raise ValueError("predictions or scores do not match the training artifact")
    environment_warnings: list[str] = []
    recorded_dependencies = report.get("dependencies") or {}
    if recorded_dependencies:
        current_dependencies = _dependency_versions()
        for name in sorted(set(recorded_dependencies) | set(current_dependencies)):
            if recorded_dependencies.get(name) != current_dependencies.get(name):
                environment_warnings.append(
                    f"dependency drift: {name} was "
                    f"{recorded_dependencies.get(name) or 'absent'} at training time, is "
                    f"{current_dependencies.get(name) or 'absent'} now — replayed predictions or "
                    f"scores may differ from the recorded run"
                )
    return environment_warnings
