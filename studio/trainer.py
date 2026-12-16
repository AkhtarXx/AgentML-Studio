"""Deterministic baselines with validation-only model selection."""

from __future__ import annotations

import copy
import functools
import hashlib
import json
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
# Wave 12 C (fixes 1-3): the shared encoding math — the SAME OOF-TE core the
# Encoder and the target_encode action speak (R2 §2.3: "the gap is wiring,
# not math" — one implementation, three consumers, no drift possible).
from studio.actions.encode import interaction_level as _interaction_level
from studio.encoding import _target_map, out_of_fold_target_encode
from studio.holdout_ledger import (
    TRAIN_FINAL_SCORING,
    VERIFY_REPLAY,
    consultation_reasons,
    record_consultation,
)
from studio.lineage import content_hash
from studio.missingness import _timestamp, cell_status


#: The pinned LightGBM candidate capacity (wave-3/5 contract; the refit may
#: scale below them under the wave-7 budget rule, never above). Wave 8
#: (KC15: "fixed 120 rounds × 31 leaves, single-threaded"; KC12: "capacity
#: still hardcoded") turns them into the ``boosting_rounds`` /
#: ``boosting_leaves`` knobs — these constants stay the DEFAULTS so every
#: historical run replays byte-identically, and the final refit's
#: cell-count tiers keep scaling *below* them (never above).
_LIGHTGBM_ROUNDS = 120
_LIGHTGBM_LEAVES = 31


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
        # Wave 12 C (fix 3, R2 §7 build #3 — the Allstate winner's move):
        # the interaction ops. ``concat_values`` joins 2-3 categorical columns
        # into one lexical level column (the winner's 2/3-way interactions;
        # missing members render as "__missing__") — the concat output is an
        # ordinary categorical column downstream and inherits the trainer's
        # categorical arbitration by construction. ``multiply``/``divide``
        # are OpenFE's numeric binary operators [V, ICML 2023] over 2-column
        # pairs (None-poisoned; divide by zero -> None). Pure per-row
        # functions — no fitting, so per-partition derivation is correct —
        # and one vocabulary with the ``interaction_features`` prep action's
        # naming (``{a}__cat__{b}`` / ``{a}__x__{b}`` / ``{a}__div__{b}``).
        "concat_values", "multiply", "divide",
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
    # Wave 12 C (fix 5, KC17) adds "smape" for regression — Web Traffic's
    # metric, priced at ~2.4 sealed SMAPE points on that comp (the rmspe
    # proxy shipped the per-entity median over the seasonal-naive the tool
    # itself carried; the zero-denominator convention: rows where target
    # and prediction are both 0 contribute 0).
    selection_metric: Literal["auto", "brier", "auc", "mae", "rmse", "logloss", "qwk", "rmspe",
                              "smape"] = "auto"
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
    # Wave 12 (B2, Panel-3 blocker #7 — "budget default honesty"; the KC12b
    # −0.036 AUC silent-tier lesson): the fixed 10s default is RETIRED.
    # ``None`` (the new default) means "unset" — train_baseline resolves it
    # to the deterministic, row-scaled ladder ``default_budget_seconds``
    # (small data 600s, scaling up to the 14400 cap; disclosed on every
    # defaulted run). The old fixed 10 was the trap the panel priced: KC3
    # measured it starving 'linear' on wide data so the naive constant won
    # at AUC 0.500 with zero headline warnings, and KC12b measured the
    # tier/capacity cost at −0.036 AUC on top of a budget the operator
    # never chose. An EXPLICIT budget_seconds is honored exactly as before
    # — byte-identical runs. The wave-10 CAP stands at 14400 (KC12b: the
    # Criteo 5M×79 rung exceeded the old 3600s cap on a 51GB VM while 2M
    # fit inside its 1393s×1.5 estimate; 14400s unblocks the 5M/10M rungs).
    budget_seconds: float | None = Field(default=None, gt=0, le=14400)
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
    # Wave 11 (fix A, KC15b finding 2 + KC14c finding 3): the RECORDED target
    # transform. "log1p" declares that the target column the rows carry is the
    # prep chain's log_transform(offset=1) output — KC15b's Rossmann
    # full-stack shape, where the model's target space is log1p(Sales) while
    # the competition metric (RMSPE) lives in the RAW space. The run's OUTPUT
    # contract moves to the metric's natural space: the sealed-test
    # predictions, the sealed scores and the deployed predict path
    # inverse-transform (expm1) before anything is scored or stored, and the
    # metric alignment fits and applies its correction THERE — KC15b measured
    # the shipped model-space alignment (log1p — factor 0.99877) HURTING
    # sealed RMSPE +0.0056 where KC15's raw-space shrink measured −0.0116,
    # and KC14c measured the log-trick "a fit-path transform (L2 on log1p →
    # expm1), not a post-fit location correction" (median-shift −23.689 gave
    # only −0.37 sealed). The pool still fits and selects in the model's
    # recorded target space — the transform is a scoring/output boundary,
    # never a re-fit. Default "none" keeps every run byte-identical.
    target_transform: Literal["none", "log1p"] = "none"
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
    # Wave 8 (fix 7, KC15: "fixed 120 rounds × 31 leaves, single-threaded";
    # KC12: "capacity still hardcoded"): the boosted candidates' capacity.
    # Defaults are EXACTLY the historical pinned values so every default
    # run replays byte-identically; the bounds (rounds 10-2000, leaves
    # 7-255) keep the knob a capacity setting, not an unbounded search.
    # The candidates fit at these values, the final refit keeps them when
    # the budget allows (fix 8 below) and the cell-count tiers scale BELOW
    # them when it cannot. Recorded in every run's config dump (the
    # artifact disclosure); the XGBoost arm mirrors the round count and
    # converts leaves to max_depth (ceil(log2(leaves)) — 31 leaves -> depth 5).
    boosting_rounds: int = Field(default=_LIGHTGBM_ROUNDS, ge=10, le=2000)
    boosting_leaves: int = Field(default=_LIGHTGBM_LEAVES, ge=7, le=255)
    # Wave 8 (fix 1, WAVE8_PLAN family table: "Pool has LightGBM only; KC12:
    # winner-side XGB variants we can't express"): a deterministic XGBoost
    # candidate joins the pool when the optional extra is importable —
    # n_jobs=1, seed pinned by the same convention as _fit_boosting,
    # tree_method "hist", eta .05 / max_depth ceil(log2(leaves)) mirroring
    # the LightGBM candidate's 120-round spirit (Allstate 1st: XGB
    # fair(0.7) + transforms; Prudential 1st: 7 cumulative XGBs). When the
    # extra is absent the arm reports "unavailable_xgboost (extra not
    # installed)" and the pool continues — the unavailable_multiclass
    # precedent, never a crash.
    boosting_xgb: bool = False
    # Wave 8 (fix 2, KC14: Santander CTP stack ran a Random Forest arm;
    # Allstate 2nd: "tuned linear matched XGB — no innate hierarchy"): a
    # scikit-learn RandomForest candidate joins the pool — n_jobs=1,
    # random_state pinned, fixed 300 trees and a min_samples_leaf=2 guard
    # (disclosed constants: the bagging-family arm is pool diversity, not a
    # row memorizer). Unavailable (graceful) when scikit-learn is absent.
    random_forest: bool = False
    # Wave 8 (fix 3, KC13b: "the remaining 0.0042 is ensembling"; KC14:
    # Porto 1st = "6-model blend, 2 single models would have been enough",
    # Allstate 1st = 81 models stacked): the three ensembling tiers, all
    # fitted on INNER-VALIDATION predictions only (never the sealed test),
    # all recorded in the artifact and replayed byte-identically by
    # verify_training_run. Mutually exclusive — a config carrying more
    # than one tier fails loudly before any pre-work.
    #   bagging — N seed-replicate refits of the SELECTED arm, predictions
    #   averaged; deterministic seed list (seed + i) % 2**31-1 from the
    #   manifest seed; N capped at 8 (the replay budget for member refits).
    ensemble_bagging: int = Field(default=1, ge=1, le=8)
    #   blend — convex weights over ALL fitted arms' inner-OOF predictions,
    #   fit by bounded pairwise coordinate descent on the selection metric
    #   (deterministic, no new dependencies); the final prediction is the
    #   weighted average of the members' train-partition refits.
    ensemble_blend: bool = False
    #   stack — a level-1 logistic (binary) / linear (regression) /
    #   softmax (multiclass) fit on the arms' inner-OOF predictions
    #   (deterministic solver), applied to the members' train refits.
    ensemble_stack: bool = False
    # Wave 8 (fix 4, KC15: a per-store-mean lookup scored 0.2916 RMSPE
    # while the trainer's raw-feature arms scored 0.4102 — "the classics
    # would have been SELECTED and are the winners' base"): the
    # time-series classics join the trainer's timeseries path as pool
    # candidates — per-entity mean, per-entity median, seasonal-naive (lag
    # = the observed dominant period) and drift, pure-Python,
    # deterministic, no new dependencies. Opt-in like every model-family
    # arm (boosting, boosting_xgb, random_forest): the arms are fitted
    # when the manifest is chronological and report unavailable when the
    # entity column is missing (the group column or a declared
    # entity_column resolves it).
    timeseries_classics: bool = False
    # Wave 12 C (fix 1 — R2 §7 build #1, KC14 §CTP: "+0.01236 AUC from count
    # features alone"): frequency/count encoding joins the trainer's matrix
    # path. Each named column gains an ``{col}_count`` numeric view — the
    # train-partition count of the row's level (missing cells are their own
    # "__missing__" level), unseen levels -> 0 at validation/test time, the
    # count map frozen in the encoder state for byte-identical replay.
    # Target-free by construction (no TE-fingerprint surface); the columns
    # must be training features. Default [] keeps every matrix byte-identical.
    frequency_encode: list[str] = Field(default_factory=list)
    # Wave 12 C (fix 2 — R2 §7 build #2): the OOF-TE arbitration arm. When
    # True and the categorical arbitration runs, a THIRD matrix path
    # competes: every categorical column as its smoothed target-mean
    # numeric column (out-of-fold on the fit rows, the full-fit map at
    # validation/test) INSTEAD of one-hot dummies or native codes —
    # sklearn's TargetEncoder regime ("useful with high cardinality, where
    # one-hot encoding would inflate the feature space" [V]). The inner
    # split decides native vs one-hot vs TE (never a default); the §2.4
    # contract is enforced in code: entity-grouped OOF folds (the manifest's
    # group/entity columns never split), empirical-Bayes smoothing
    # (smooth='auto' semantics — studio.encoding._target_map, the exact math
    # the Encoder and the target_encode action speak), prior fallback for
    # unseen levels, fold seed = manifest.seed frozen and recorded in the
    # encoder state + the arbitration record. A GLOBAL (non-OOF) fit is a
    # refusal, not a config (te_folds >= 2; in-loop target encoding
    # inflated ROC-AUC by +2.42 points on average, 95% CI 0.62-4.89 —
    # Sharma 2026, arXiv:2611.18598 [V]; sklearn's cross-fitting demo:
    # train 0.858 vs test 0.634 [V]). Binary/regression only — k>2 targets
    # fail loudly (multiclass TE needs per-class statistics).
    target_encode: bool = False
    te_folds: int = Field(default=5, ge=2, le=10)
    # Wave 12 C (fix 3 — R2 §7 build #3, the Allstate residual: tool
    # 1185.68 vs winner 1109.71 is interactions vocabulary): the budgeted
    # interaction search. K = the number of interaction features that may
    # SURVIVE the pruning (0 = off, byte-identical). Candidates are
    # generated from the declared features (categorical 2-way concat pairs
    # + numeric x,/ pairs, generation capped and disclosed), evaluated by a
    # deterministic univariate association on the INNER-VALIDATION rows
    # only (variance share for concat levels, |Pearson r| for arithmetic
    # pairs — OpenFE-style coarse pruning, never the sealed test), and the
    # survivors ride the pool arms as derived features (recorded in the
    # report and the artifact; decision-free replay).
    interaction_search: int = Field(default=0, ge=0, le=12)
    # Wave 12 C (fix 4 — R2 §7 build #4, Jahrer [V]: "Input normalization
    # for gradient-based models such as neural nets is critical. For
    # lightgbm/xgb it does not matter"; global scaling measured ~0 — Sharma
    # 2026 [V]): arm-scoped matrix scaling for the LINEAR arms only
    # (linear, linear_cv). "standardize" = per-column mean/std;
    # "rankgauss" = the Porto winner's rank -> Gaussian transform
    # (rank -> uniform -> inverse normal CDF) on a bounded quantile grid.
    # Fitted on the arm's own TRAINING matrix, frozen in the model artifact
    # (verify_training_run replays it byte-identically), applied at predict;
    # the leading intercept column is never scaled; the GBM/RF arms never
    # see a scaled matrix (byte-identical with or without the option).
    # NEVER a global/default setting ("never global" — R2).
    scale_features: Literal["none", "standardize", "rankgauss"] = "none"


# --- Wave 12 (B2, Panel-3 blocker #7): the row-scaled budget default ------------


#: The unset-``budget_seconds`` ladder. When the config leaves the budget
#: unset, ``train_baseline`` resolves it to the first rung whose row bound
#: covers the manifest row count (else the cap) — a deterministic function
#: of the row count, disclosed on every defaulted run so the budget the run
#: actually used is never a silent choice. Rung sizing follows the
#: campaign's own measurements: 600s covers every small-data pool the
#: corpus ran and clears the largest measured small-data pre-work (KC7:
#: 718s of unbudgeted screen pre-work billed by a default-10 run), 1800s
#: the ~1M-row rungs (KC12b's 1M×79 fit comfortably), 3600s the ≤5M rungs
#: (the historical cap; KC12's 500k×469 refit completed at 1250.9s), 7200s
#: the ≤20M rungs, and the 14400 cap above that (KC12b: the Criteo 5M rung
#: exceeded 3600 on a 51GB VM — big-RAM machines want bigger budgets).
_BUDGET_LADDER: tuple[tuple[int, float], ...] = (
    (100_000, 600.0),
    (1_000_000, 1800.0),
    (5_000_000, 3600.0),
    (20_000_000, 7200.0),
)
_BUDGET_LADDER_CAP = 14400.0


def default_budget_seconds(row_count: int) -> float:
    """The unset-``budget_seconds`` default for ``row_count`` training rows.

    Wave 12 (B2, Panel-3 blocker #7): the deterministic row-scaled ladder —
    the first :data:`_BUDGET_LADDER` rung whose row bound covers the count,
    else :data:`_BUDGET_LADDER_CAP`. Disclosed in the report on every
    defaulted run (the ladder note + the resolved value in the config dump).
    """
    for bound, seconds in _BUDGET_LADDER:
        if row_count <= bound:
            return seconds
    return _BUDGET_LADDER_CAP


def resolve_default_budget(config: TrainingConfig, row_count: int) -> TrainingConfig:
    """Resolve an unset ``budget_seconds`` to the row-scaled ladder (wave-12 B2).

    An explicit budget passes through UNTOUCHED (byte-identical runs); only
    ``None`` resolves. The resolved value lands in the run's config dump —
    the budget the run actually used is recorded, never silent.
    """
    if config.budget_seconds is not None:
        return config
    return config.model_copy(update={"budget_seconds": default_budget_seconds(row_count)})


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


#: Wave 10 (fix 3, the W4-D Rossmann finding): the sources whose code defines
#: the encoder/feature layout a training artifact was fitted under — the
#: encoder and matrix emission plan (trainer.py: _fit_encoder/_matrix/
#: _categorical_plan/_derive), the missingness rules, the derived-feature
#: helpers the derive pass shares with the prep actions, and the shared
#: dirty-numeric parsers. A change to ANY of them can change the fitted
#: artifact (wave-8's string code-map change is the measured case), so
#: together they are the "encoder generation". This is the datalake
#: runs-cache engine-fingerprint concept (datalake._engine_fingerprint)
#: reused for the trainer's replay contract — code only: the environment
#: rides the report's dependency stamp, whose drift verify already reports
#: as warnings.
_ENCODER_FINGERPRINT_SOURCES = (
    "studio/trainer.py",
    "studio/missingness.py",
    "studio/actions/derive.py",
    "libs/harness_core/profiler.py",
)


@functools.lru_cache(maxsize=1)
def _encoder_fingerprint() -> str:
    """Hash of the encoder-generation sources (wave 10, fix 3).

    Recorded in every model artifact at fit time; verify_training_run
    compares it against the current code's fingerprint and, when they
    differ, raises the actionable stale-artifact message instead of a bare
    replay mismatch (the W4-D Rossmann finding: KC15's pre-wave-8 sealed
    report failed verify under main cc4370f with the raw "fitted model or
    encoder disagrees with training partition" after wave-8's code-map
    encoder change made pre-wave-8 artifacts unverifiable). Honest by
    design: an artifact verifies under the code that fit it — cross-
    generation verification is out of scope; refit under current code to
    verify, or replay on the fitting commit.
    """
    repo = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for relative in _ENCODER_FINGERPRINT_SOURCES:
        digest.update(relative.encode("utf-8"))
        digest.update((repo / relative).read_bytes())
    return digest.hexdigest()[:16]


def _stale_artifact_message(detail: str) -> str:
    """The actionable stale-artifact message (wave 10, fix 3 — the W4-D
    Rossmann finding: the raw mismatch error said nothing the operator
    could act on; this message says what likely happened and what to do)."""
    return (
        "artifact predates the current encoder generation "
        f"({detail}) — an artifact verifies under the code that fit it: "
        "refit under current code to verify, or replay on the fitting commit"
    )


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
            elif spec.operation == "concat_values":
                # Wave 12 C (fix 3): the Allstate winner's concat interaction —
                # one lexical level per member combination, missing members as
                # their own "__missing__" level (the Encoder's convention; one
                # vocabulary with the interaction_features action).
                value = "__".join(_interaction_level(source.get(name)) for name in spec.columns)
            elif spec.operation == "multiply":
                # Wave 12 C (fix 3): OpenFE's numeric binary operators [V] —
                # pure per-row arithmetic, None-poisoned like every other op.
                second = parse_dirty_numeric(source.get(spec.columns[1]))
                value = first * second if first is not None and second is not None else None
            elif spec.operation == "divide":
                second = parse_dirty_numeric(source.get(spec.columns[1]))
                value = None if (first is None or second is None or second == 0.0) else first / second
            else:
                value = math.log1p(abs(first)) if first is not None else None
            # Wave 12 C (fix 3): concat_values produces STRING levels (lexical
            # interaction columns — categoricals downstream); every other op
            # produces floats, whose finiteness is still enforced.
            if value is not None and not isinstance(value, str) and not math.isfinite(value):
                value = None
            row[spec.name] = value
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


def _string_nominal_codes(observed):
    """Code map for a STRING-coded nominal column (wave 8, fix 6 — KC12).

    KC12 measured Criteo's 26 hex-string categorical columns taking top-16
    one-hot dummies (469-col matrices; the 1M-row rung died in matrix
    builds) because the wave-3 code-map path keyed on integers only —
    "string→int code maps would cut matrix memory ~50× AND unlock the
    interaction signal." Levels kept: the top
    ``_INT_CATEGORY_MAX_DISTINCT`` (1,000 — the integer path's own cap)
    by the one-hot path's ordering rule (count desc, level asc), then
    codes assigned by LEXICAL sort ("deterministic sorted-level→int code
    map"). Rarer tail levels and unseen values fall to ``missing_code``
    exactly like unseen integers — the disclosed residual gap vs. the
    winner's full-vocabulary FFM (KC12's own deep-water note). A
    single-level column is a constant, not a vocabulary: None.
    """
    counts = Counter(str(value) for value in observed)
    if len(counts) < 2:
        return None
    kept = sorted(sorted(counts, key=lambda level: (-counts[level], level))
                  [:_INT_CATEGORY_MAX_DISTINCT])
    return {"codes": {level: code for code, level in enumerate(kept)},
            "missing_code": len(kept)}


def _fit_encoder(rows, columns, sentinels, entities=frozenset(), *, counts=(), te=False,
                 y=None, group_columns=(), folds=5, seed=0):
    """Fit the design-matrix encoder on one partition's rows.

    Wave 12 C extends the state (opt-in keys only — default runs produce the
    byte-identical historical state):

    * ``counts`` — the named columns gain ``info["count_map"]`` (the
      train-partition level counts, missing-as-level; R2 §7 build #1).
    * ``te=True`` — every categorical column gains ``info["te"]``: the
      full-fit smoothed map (the transform side), the per-row OOF values
      aligned to THIS partition (the fit side), and the recorded contract
      (folds, seed, group columns, smoothing) for replay (R2 §7 build #2).
      ``y`` must be the parsed target aligned to ``rows``.
    """
    encoded = {}
    # Wave 12 C: capture the opt-in param names up front — the typing loop
    # below rebinds ``counts`` as a per-column Counter.
    count_columns = list(counts)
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
            # Wave 8 (fix 6, KC12): string-coded nominals get the same
            # sorted-level→int code map integer-coded nominals have had
            # since wave 3 — the native-categorical paths read it, the
            # one-hot top-16 treatment stays the non-native fallback.
            encoded[column] = {"kind": "categorical", "categories": categories,
                               "fill": categories[0],
                               **(string_codes if (string_codes := _string_nominal_codes(observed)) is not None else {})}
    # Wave 12 C (fix 1, R2 §7 build #1): the frequency/count maps — the
    # train-partition count of each level (missing cells as their own
    # "__missing__" level), frozen in the state so validation/test rows read
    # the TRAIN counts (unseen -> 0) and the replay reproduces them exactly.
    for column in count_columns:
        if column not in encoded:
            raise ValueError(f"frequency_encode: column {column!r} is not part of the matrix")
        encoded[column]["count_map"] = dict(
            Counter(_interaction_level(row.get(column)) for row in rows))
    if te:
        # Wave 12 C (fix 2, R2 §7 build #2): the OOF-TE maps for every
        # categorical column — the §2.4 contract in code: entity-grouped
        # folds (whole entities per fold via the joint group key), the
        # shared empirical-Bayes smoothing, prior fallback for unseen
        # levels, and the fold structure (folds + seed + group columns)
        # recorded in the state so verify_training_run replays the exact
        # OOF values. A global fit is not expressible here — the maps are
        # out-of-fold by construction.
        if y is None:
            raise ValueError("target_encode: the TE maps need the parsed target (y) aligned to the rows")
        group_keys = None
        if group_columns:
            group_columns = list(group_columns)
            group_keys = ["__".join(_interaction_level(row.get(name)) for name in group_columns)
                          for row in rows]
        y = np.asarray(y, dtype=float)
        for column, info in encoded.items():
            if info["kind"] != "categorical":
                continue
            keys = [_interaction_level(row.get(column)) for row in rows]
            mapping = _target_map(keys, y)
            oof = out_of_fold_target_encode(keys, y, group_keys=group_keys,
                                            folds=folds, seed=seed)
            info["te"] = {"prior": mapping["prior"], "levels": mapping["levels"],
                          "oof": [float(value) for value in oof], "folds": int(folds),
                          "seed": int(seed), "group": list(group_columns) or None,
                          "smooth": "auto"}
    return encoded


def _categorical_plan(encoder, native, te=False):
    """Per-column emission plan shared by the matrix width and column-index walks.

    Wave 12 C: entries are ``(column, info, mode, count_extra)`` where mode is
    ``numeric``/``native``/``onehot``/``te``/``unresolved`` and ``count_extra``
    marks a column with a frequency-encode count map (an extra numeric view
    appended inside the column's block, before its missing flag). ``te=True``
    (the wave-12-C TE arbitration arm) emits every categorical column as its
    OOF-TE numeric value instead of dummies or codes.
    """
    plan = []
    for column, info in encoder.items():
        count_extra = bool(info.get("count_map"))
        kind = info["kind"]
        if kind == "numeric":
            plan.append((column, info, "numeric", count_extra))
        elif kind == "categorical":
            if te:
                plan.append((column, info, "te", count_extra))
            elif native and "codes" in info:
                plan.append((column, info, "native", count_extra))
            else:
                plan.append((column, info, "onehot", count_extra))
        else:
            plan.append((column, info, "unresolved", count_extra))
    return plan


#: Per-mode main-block width (the count extra and the missing flag ride on
#: top of this; see :func:`_block_width`).
def _block_width(mode, info, count_extra):
    width = {"numeric": 2, "native": 2, "te": 2}.get(mode)
    if width is None:
        width = 1 + len(info["categories"]) if mode == "onehot" else 1
    return width + (1 if count_extra else 0)


def _categorical_feature(encoder, native=False, te=False):
    """Matrix column indices (0-based, past the leading intercept) of native code columns."""
    indices, offset = [], 1
    for _, info, mode, count_extra in _categorical_plan(encoder, native, te):
        if mode == "native":
            indices.append(offset)
        offset += _block_width(mode, info, count_extra)
    return indices


def _matrix_width(encoder, native, te=False):
    """Design-matrix width under the emission plan (fix wave 7, KC12/KC14:
    the refit budget scales on the exact cell count the matrix will cost)."""
    return 1 + sum(_block_width(mode, info, count_extra)
                   for _, info, mode, count_extra in _categorical_plan(encoder, native, te))


def _matrix(rows, encoder, sentinels, *, native=False, te=False, oof=False):
    if not rows:
        raise ValueError("a training or evaluation partition is empty")
    plan = _categorical_plan(encoder, native, te)
    if te and oof:
        # The TE train matrix reads each row's OOF value; a mismatch means
        # the matrix is being built from rows the encoder was never fitted
        # on — refuse loudly, never encode silently wrong.
        for _, info, mode, _ in plan:
            if mode == "te" and len(info["te"]["oof"]) != len(rows):
                raise ValueError(
                    "target_encode: the OOF value list does not match the rows being encoded — "
                    "train matrices must be built from the partition the encoder was fitted on"
                )
    matrix = np.empty((len(rows), _matrix_width(encoder, native, te)), dtype=float)
    for index, row in enumerate(rows):
        vector = [1.]
        for column, info, mode, count_extra in plan:
            value = row.get(column)
            missing = cell_status(value, numeric=False, sentinels=sentinels) != "observed"
            flag = missing
            if mode == "numeric":
                parsed = None if missing else parse_dirty_numeric(value)
                if parsed is None:
                    flag = True
                x = info["fill"] if parsed is None else parsed / info["scale"]
                vector.append(min(max((x - info["center"]) / info["spread"], -20.), 20.))
            elif mode == "te":
                # Wave 12 C (fix 2, R2 §7 build #2): the categorical column's
                # smoothed target-mean view — the TRAIN rows read their
                # out-of-fold value (each row encoded by the other folds' map;
                # the +2.42 AUC in-loop inflation refusal is the fit-side
                # contract), validation/test rows read the full-fit map with
                # the prior fallback for unseen levels (sklearn's
                # fit_transform/transform asymmetry — the legal serving shape).
                te_info = info["te"]
                if oof:
                    vector.append(float(te_info["oof"][index]))
                else:
                    level = _interaction_level(value)
                    vector.append(float(te_info["levels"].get(level, te_info["prior"])))
            elif mode == "native":
                # Native code column (KC5 §3.7): raw non-negative code,
                # never scaled/centred/clipped — LightGBM's categorical
                # split needs the integer codes intact. Blank, sentinel,
                # unparseable and unseen values all fall to missing_code
                # (the one-hot path's all-zero dummies analogue); only
                # the genuinely missing/unparseable ones raise the flag.
                # Wave 8 (fix 6, KC12): the raw STRING key is looked up
                # first, so a hex level ("a1b2") resolves without a
                # numeric parse; canonical integers hit the same key
                # either way (str(int(7.0)) == "7"), which keeps every
                # integer-code column's matrix byte-identical.
                code = info["missing_code"]
                if missing:
                    flag = True
                elif (raw := str(value)) in info["codes"]:
                    code = info["codes"][raw]
                else:
                    parsed = parse_dirty_numeric(value)
                    if parsed is None:
                        flag = True
                    elif parsed == int(parsed):
                        code = info["codes"].get(str(int(parsed)), info["missing_code"])
                vector.append(float(code))
            elif mode == "onehot":
                x = info["fill"] if missing else str(value)
                vector.extend(float(x == category) for category in info["categories"])
            if count_extra:
                # Wave 12 C (fix 1): the frequency-encode count view — the
                # train-partition count of the row's level (the map is frozen
                # in the state; unseen levels count 0, missing cells count
                # their own "__missing__" level — encoding.py:122's contract).
                vector.append(float(info["count_map"].get(_interaction_level(value), 0)))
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


# --- Wave 12 C (fix 4, R2 §7 build #4): the arm-scoped matrix scaler ------------
#
# Jahrer (Porto 2017 1st place [V]): "Input normalization for gradient-based
# models such as neural nets is critical. For lightgbm/xgb it does not
# matter." Global scaling measured ~0 in the 2026 controlled benchmark
# (Sharma 2026 [V] — repo doc 11 F18). So the scaling is ARM-SCOPED: only
# the linear arms (linear, linear_cv) ever see a scaled matrix, the scaler
# is fitted on the arm's own TRAINING partition (never validation/test —
# the textbook preprocessing leak), and the frozen parameters travel in the
# model artifact so verify_training_run replays them byte-identically.
#
# RankGauss (the Porto winner's NN-side transform [V]): rank -> uniform ->
# inverse normal CDF. The exact per-value rank table is unbounded state, so
# the recorded transform is a fixed K-point empirical-quantile grid per
# column: a new value maps to u = (count of grid points <= x + 0.5) / K and
# then to the normal quantile — the SAME function for the fit matrix and
# every prediction matrix (self-consistent by construction), deterministic,
# bounded in the artifact.

#: The RankGauss quantile-grid resolution (the bounded replay state —
#: sklearn's QuantileTransformer default is 1000; 1001 midpoints).
_RANKGAUSS_GRID = 1001

# Acklam's rational approximation to the inverse normal CDF (the standard
# reference implementation — fixed coefficients, ~1.15e-9 relative error;
# deterministic, dependency-free). https://www.wikipython.com — the method is
# folklore-standard; the coefficients below are the canonical set.
_ACKLAM_A = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_ACKLAM_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01)
_ACKLAM_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_ACKLAM_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
             3.754408661907416e+00)


def _normal_ppf(u):
    """The standard-normal inverse CDF at ``u`` in (0, 1) — Acklam's rational
    approximation (deterministic, pure numpy/stdlib; no scipy in the
    minimal trainer environment)."""
    u = np.asarray(u, dtype=float)
    lower, upper = 0.02425, 1 - 0.02425
    x = np.empty_like(u)
    small = u < lower
    if small.any():
        q = np.sqrt(-2 * np.log(u[small]))
        x[small] = ((((((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q + _ACKLAM_C[3]) * q
                     + _ACKLAM_C[4]) * q + _ACKLAM_C[5]) / ((((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q
                                                              + _ACKLAM_D[2]) * q + _ACKLAM_D[3]) * q + 1))
    centre = (u >= lower) & (u <= upper)
    if centre.any():
        q = u[centre] - 0.5
        r = q * q
        x[centre] = ((((((_ACKLAM_A[0] * r + _ACKLAM_A[1]) * r + _ACKLAM_A[2]) * r + _ACKLAM_A[3]) * r
                      + _ACKLAM_A[4]) * r + _ACKLAM_A[5]) * q / (((((_ACKLAM_B[0] * r + _ACKLAM_B[1]) * r
                                                                  + _ACKLAM_B[2]) * r + _ACKLAM_B[3]) * r
                                                                 + _ACKLAM_B[4]) * r + 1))
    big = u > upper
    if big.any():
        q = np.sqrt(-2 * np.log(1 - u[big]))
        x[big] = -((((((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q + _ACKLAM_C[3]) * q
                    + _ACKLAM_C[4]) * q + _ACKLAM_C[5]) / ((((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q
                                                             + _ACKLAM_D[2]) * q + _ACKLAM_D[3]) * q + 1))
    return x


def _fit_scaler(matrix, kind):
    """Fit the arm-scoped scaler on a TRAINING matrix (wave 12 C, fix 4).

    The leading intercept column (index 0) is never scaled — the linear
    solvers fold the constant into weights[0]. Returns the frozen, JSON-safe
    record carried in the model artifact.
    """
    data = np.asarray(matrix, dtype=float)[:, 1:]
    if kind == "standardize":
        mean = data.mean(axis=0)
        spread = data.std(axis=0)
        return {"kind": "standardize",
                "mean": [float(value) for value in mean],
                "std": [float(value) if value > 0 else 1.0 for value in spread]}
    if kind == "rankgauss":
        grid = np.quantile(data, (np.arange(_RANKGAUSS_GRID) + 0.5) / _RANKGAUSS_GRID, axis=0)
        return {"kind": "rankgauss",
                "grid": [[float(value) for value in column] for column in grid.T]}
    raise ValueError(f"scale_features: unknown scaling kind {kind!r}")


def _apply_scaler(matrix, scaler):
    """Replay the recorded scaler exactly: (x - mean)/std, or rank -> ppf(grid)."""
    matrix = np.asarray(matrix, dtype=float)
    data = matrix[:, 1:]
    if scaler["kind"] == "standardize":
        scaled = (data - np.asarray(scaler["mean"])) / np.asarray(scaler["std"])
    else:
        grid = np.asarray(scaler["grid"], dtype=float)  # (columns, grid points)
        k = grid.shape[1]
        # u = (count of grid points <= x + 0.5) / (k + 1) — the bounded
        # empirical-CDF midpoint, always inside (0, 1) even for values beyond
        # the grid's ends; the SAME mapping for fit and predict.
        ranks = np.empty_like(data)
        for column in range(data.shape[1]):
            ordered = grid[column]
            position = np.searchsorted(ordered, data[:, column], side="right")
            ranks[:, column] = (position + 0.5) / (k + 1)
        scaled = _normal_ppf(ranks)
    out = matrix.copy()
    out[:, 1:] = scaled
    return out


def _predict(matrix, model):
    # Wave 12 C (fix 4): arm-scoped scaling — a model carrying a scaler was
    # fitted on the SCALED matrix, so every prediction path must scale first.
    # Models without the stamp (every arm on the default config) never touch
    # it — byte-identical predictions.
    if model.get("scaler") is not None:
        matrix = _apply_scaler(np.asarray(matrix, dtype=float), model["scaler"])
    if model["kind"] == "lightgbm":
        import lightgbm as lgb

        return lgb.Booster(model_str=model["text"]).predict(matrix, num_threads=1)
    # Wave 8 (fixes 1-3): the new pool arms and the multiclass stacker.
    if model["kind"] == "xgboost":
        return _predict_xgboost(matrix, model)
    if model["kind"] == "random_forest":
        return _predict_random_forest(matrix, model)
    if model["kind"] == "multiclass_logistic":
        return _predict_softmax(matrix, model)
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


# --- Wave 8 (fix 1, WAVE8_PLAN: "Pool has LightGBM only; KC12: winner-side
# XGB variants we can't express") — the XGBoost pool arm ------------------------
#
# 20+ winner solutions across KC1-KC15 ran XGBoost (Allstate 1st: XGB
# fair(0.7) + transforms; Prudential 1st: 7 cumulative XGBs + median; the
# Otto/Santander stacks). The arm mirrors the LightGBM candidate's
# deterministic discipline: n_jobs=1, seed pinned by the same convention
# as _fit_boosting (seed % 2**31-1), tree_method "hist", and the capacity
# knobs' own values (boosting_rounds rounds, eta .05, max_depth
# ceil(log2(boosting_leaves)) — 120/31's spirit: 31 leaves ~= a depth-5
# tree). Regression objectives follow boosting_objective (L1 ->
# reg:absoluteerror, L2 -> reg:squarederror, tweedie -> reg:tweedie) so
# the pool's objective contract is one vocabulary; classification keeps
# XGB's own binary:logistic / multi:softprob. The model stores the
# booster's JSON (save_raw) — byte-stable across processes for a pinned
# xgboost (measured), replayed by refit-and-compare exactly like the
# LightGBM text.


def _xgboost_available() -> bool:
    """Is the optional boosting-xgb extra importable? (graceful-unavailable gate)."""
    try:
        import xgboost  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True


class _XGBoostNativeUnavailable(Exception):
    """The XGB native-categorical path cannot run (wave 10, fix 2) — never a
    run failure: the pool reports the arm unavailable (the
    unavailable_multiclass precedent) and the arbitration falls to one-hot
    with the reason disclosed."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _xgboost_params(config, labels):
    """XGBoost objective parameters, mirroring :func:`_boosting_params`."""
    if config.task == "regression":
        if config.boosting_objective == "tweedie":
            return {"objective": "reg:tweedie", "tweedie_variance_power": config.tweedie_variance_power}
        return {"objective": ("reg:absoluteerror" if config.boosting_objective == "regression_l1"
                              else "reg:squarederror")}
    if labels is not None and len(labels) > 2:
        return {"objective": "multi:softprob", "num_class": len(labels)}
    return {"objective": "binary:logistic"}


def _fit_xgboost(matrix, values, task, seed, deadline, *, objective=None, num_class=None,
                 tweedie_variance_power=None, rounds=None, leaves=None,
                 categorical_feature=(), categorical_levels=None):
    import xgboost as xgb
    from xgboost import XGBClassifier, XGBRegressor

    if time.monotonic() >= deadline:
        raise TimeoutError("candidate exceeded the training budget")
    params = {
        "n_estimators": _LIGHTGBM_ROUNDS if rounds is None else rounds,
        "max_depth": max(1, int(math.ceil(math.log2(max(2, _LIGHTGBM_LEAVES if leaves is None else leaves))))),
        "learning_rate": .05, "tree_method": "hist", "n_jobs": 1,
        "random_state": seed % (2**31 - 1), "verbosity": 0,
    }
    if objective is not None:
        params["objective"] = objective
    if num_class is not None:
        params["num_class"] = num_class
    if tweedie_variance_power is not None:
        params["tweedie_variance_power"] = tweedie_variance_power
    fit_input = matrix
    if categorical_feature:
        # Wave 10 (fix 2, the w5-criteo finding: "_resolve_native is
        # lightgbm-only — the XGB arm rides the one-hot matrix while
        # lightgbm gets the code-mapped matrix"; on Criteo 1M: 469 cols vs
        # 79): the arm now consumes the SAME code-mapped matrix the
        # lightgbm native path builds, expressed the way XGBoost >= 2 needs
        # it — category-dtype columns + enable_categorical on the CPU hist
        # path, deterministic with n_jobs=1 + the pinned seed (save_raw
        # measured byte-identical in-process and across processes on
        # xgboost 3.2.0 for the binary/multiclass/regression objectives).
        # The category vocabulary is the FULL code range 0..missing_code per
        # column (a fit matrix never sees missing_code unless a training
        # row is missing, but predict matrices can) — the SAME explicit
        # range at fit and predict time keeps pandas' code assignment
        # identical on both sides, so codes unseen at fit resolve exactly
        # like the fitted vocabulary.
        try:
            import pandas as pd
        except ImportError as exc:
            raise _XGBoostNativeUnavailable(
                "xgboost_native (pandas not installed — the native categorical "
                "path needs pandas category dtypes)") from exc
        frame = pd.DataFrame(matrix)
        for index, levels in zip(categorical_feature, categorical_levels):
            frame[index] = pd.Categorical(frame[index].to_numpy(), categories=range(int(levels)))
        fit_input = frame
        params["enable_categorical"] = True
    estimator = (XGBClassifier if task == "classification" else XGBRegressor)(**params)
    estimator.fit(fit_input, values)
    if time.monotonic() >= deadline:
        raise TimeoutError("candidate exceeded the training budget")
    model = {"kind": "xgboost", "version": xgb.__version__, "task": task,
             "text": estimator.get_booster().save_raw(raw_format="json").decode("utf-8")}
    if categorical_feature:
        # The native stamp (the lightgbm candidate's own KC5 §3.7
        # convention, extended to the arm): replay and monitor rebuild the
        # code-column matrix AND its category-dtype frame from these
        # markers, and verify_training_run's artifact equality binds them.
        model["categorical"] = [int(column) for column in categorical_feature]
        model["categorical_levels"] = [int(levels) for levels in categorical_levels]
    return model


def _predict_xgboost(matrix, model):
    """Booster-from-JSON prediction (byte-identical to the fitted estimator).

    Wave 10 (fix 2): a native-categorical model rebuilds the category-dtype
    frame from its recorded stamps before the DMatrix — the same explicit
    code ranges the fit used, so the code assignment cannot drift between
    fit and predict (measured: reloaded-booster predictions match the
    fitted estimator exactly, including codes unseen at fit time).
    """
    import xgboost as xgb

    codes = model.get("categorical") or []
    if codes:
        import pandas as pd

        frame = pd.DataFrame(np.asarray(matrix, dtype=float))
        for index, levels in zip(codes, model["categorical_levels"]):
            frame[index] = pd.Categorical(frame[index].to_numpy(), categories=range(int(levels)))
        dmatrix = xgb.DMatrix(frame, enable_categorical=True)
    else:
        dmatrix = xgb.DMatrix(matrix)
    booster = xgb.Booster()
    booster.load_model(bytearray(model["text"].encode("utf-8")))
    return booster.predict(dmatrix)


# --- Wave 8 (fix 2, KC14: Santander CTP's RF arm; Allstate 2nd: "tuned
# linear matched XGB — no innate hierarchy") — the Random Forest pool arm -------
#
# The bagging-family arm the pool never had. Fixed, disclosed constants:
# 300 trees (the spec's own example), min_samples_leaf=2 as the
# memorization guard (a split must leave a pair of rows — the trainer's
# leakage discipline applied to leaf growth; identifiers are screened
# out before the matrix regardless), n_jobs=1 and random_state pinned by
# the same seed convention as _fit_boosting. The fitted forest pickles
# deterministically for a pinned scikit-learn (measured byte-identical
# across processes), stored base64 in the artifact — the same
# refit-and-compare replay the Ridge candidate's weights have always had.

#: Fixed tree count for the Random Forest arm (disclosed constant).
_RF_ESTIMATORS = 300
#: Leaf-size guard (disclosed constant): no single-row leaves.
_RF_MIN_SAMPLES_LEAF = 2


def _fit_random_forest(matrix, values, task, seed, deadline):
    import sklearn
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    if time.monotonic() >= deadline:
        raise TimeoutError("candidate exceeded the training budget")
    estimator = (RandomForestClassifier if task == "classification" else RandomForestRegressor)(
        n_estimators=_RF_ESTIMATORS, min_samples_leaf=_RF_MIN_SAMPLES_LEAF,
        n_jobs=1, random_state=seed % (2**31 - 1))
    estimator.fit(matrix, values)
    if time.monotonic() >= deadline:
        raise TimeoutError("candidate exceeded the training budget")
    import base64
    import pickle

    return {"kind": "random_forest", "version": sklearn.__version__, "task": task,
            "estimator": base64.b64encode(pickle.dumps(estimator)).decode("ascii")}


def _predict_random_forest(matrix, model):
    """Unpickle the recorded forest; binary folds to the positive-class column."""
    import base64
    import pickle

    estimator = pickle.loads(base64.b64decode(model["estimator"]))
    if model["task"] == "classification":
        probabilities = estimator.predict_proba(matrix)
        return probabilities if probabilities.shape[1] > 2 else probabilities[:, 1]
    return estimator.predict(matrix)


# --- Wave 8 (fix 3, KC13b: "the remaining 0.0042 is ensembling") — the tiers ----


def _ensemble_seeds(seed, count):
    """Deterministic bagging member seeds: (seed + i) % 2**31 - 1, i = 0..N-1.

    Derived from the manifest seed only — Porto-style seed bags are
    standard winner tooling; the list is recorded in the artifact so
    verify_training_run replays every member's refit exactly.
    """
    return [(seed + index) % (2**31 - 1) for index in range(count)]


#: Blend weight-search ladder and passes (fix 3, KC14 Porto: "6-model
#: blend"): bounded pairwise coordinate descent on the simplex — move mass
#: δ from member j to member i, accept strictly-better selection metric,
#: ties keep the incumbent. Deterministic; the wall-clock deadline only
#: ever TRUNCATES the search (the outcome is recorded and replayed, never
#: re-decided — the same contract the refit plan has).
_BLEND_LADDER = (0.25, 0.125, 0.0625, 0.03125, 0.015625)
_BLEND_PASSES = 3


def _fit_blend_weights(member_predictions, y_valid, metric, scoring_task, incumbent, deadline):
    """Convex blend weights over the members' inner-OOF predictions.

    Starts from the pool's own winner (one-hot on the selected arm — the
    blend can never select worse than the pool did) and runs bounded
    pairwise coordinate descent: for each ordered pair, for each δ in the
    ladder (coarse to fine), move δ from j to i when the selection metric
    strictly improves. Convexity holds by construction (w >= 0, sum = 1).
    Pure numpy + the shared scores() — no new dependencies. Returns
    ``(weights, truncated)``; ``truncated`` means the deadline stopped the
    search early (the recorded outcome is what replays).
    """
    members = len(member_predictions)
    weights = [0.0] * members
    weights[incumbent] = 1.0
    include_logloss = metric == "logloss"

    def blended_score(candidate_weights):
        blended = np.zeros_like(np.asarray(member_predictions[0], dtype=float))
        for weight, prediction in zip(candidate_weights, member_predictions):
            if weight:
                blended = blended + weight * np.asarray(prediction, dtype=float)
        return scores(y_valid, blended, scoring_task, include_logloss=include_logloss).get(metric)

    best = blended_score(weights)
    truncated = False
    for _ in range(_BLEND_PASSES):
        improved = False
        for target in range(members):
            for source in range(members):
                if target == source:
                    continue
                for delta in _BLEND_LADDER:
                    if weights[source] < delta:
                        continue
                    if time.monotonic() >= deadline:
                        truncated = True
                        return weights, truncated
                    candidate_weights = list(weights)
                    candidate_weights[target] += delta
                    candidate_weights[source] -= delta
                    candidate_score = blended_score(candidate_weights)
                    if _selection_improves(candidate_score, best, metric):
                        weights, best = candidate_weights, candidate_score
                        improved = True
        if not improved:
            break
    return weights, truncated


def _fit_softmax(matrix, values, k, deadline):
    """Deterministic multinomial logistic fit for the multiclass stacker.

    The level-1 learner for k>2 stacking (fix 3, KC13b: Prudential's
    winner ensembled 7 cumulative XGBs): plain gradient descent on the mean
    cross-entropy, the same fixed-160-iteration / fixed-step contract the
    pool's own :func:`_fit` has (L2 .015 on the non-intercept weights),
    so the stacker's coefficients replay byte-identically.
    """
    values = np.asarray(values, dtype=np.int64)
    weights = np.zeros((matrix.shape[1], k))
    step = min(.25, 1 / max(1., float(np.sum(matrix * matrix)) / len(matrix)))
    for _ in range(160):
        if time.monotonic() >= deadline:
            raise TimeoutError("candidate exceeded the training budget")
        logits = np.clip(matrix @ weights, -35, 35)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        probabilities[np.arange(len(values)), values] -= 1.0
        gradient = matrix.T @ probabilities / len(matrix)
        gradient[1:] += .015 * weights[1:]
        weights -= step * gradient
    return {"kind": "multiclass_logistic", "k": k,
            "weights": [[float(value) for value in row] for row in weights.T]}


def _predict_softmax(matrix, model):
    """Softmax over the recorded stacker coefficients."""
    logits = np.clip(matrix @ np.asarray(model["weights"], dtype=float).T, -35, 35)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def _stack_design(member_predictions, multiclass):
    """Level-1 design matrix: intercept + one column per member (k per
    member for multiclass (n, k) prediction matrices)."""
    columns = [np.ones(len(member_predictions[0]))]
    for prediction in member_predictions:
        prediction = np.asarray(prediction, dtype=float)
        columns.extend(prediction.T if multiclass else [prediction.ravel()])
    return np.column_stack(columns)


# --- Wave 8 (fix 4, KC15: per-store-mean 0.2916 RMSPE vs our raw 0.4102) -------
#
# The time-series classics join the trainer's timeseries path as POOL
# CANDIDATES: per-entity mean, per-entity median, seasonal-naive (lag =
# the observed dominant period) and per-entity drift — the family KC15
# measured BEATING the trainer's raw-feature arms ("the classics would
# have been SELECTED and are the winners' base"). Pure Python + numpy,
# deterministic, no new dependencies. The arms are opt-in
# (timeseries_classics=True), join only when the manifest is
# chronological (the lag/rolling_stat contract), and resolve their entity
# from the manifest's group column or a declared entity_column; without
# one they report unavailable honestly instead of failing the run.

#: The four classic arms, in pool order.
_TS_CLASSIC_CANDIDATES = ("ts_entity_mean", "ts_entity_median", "ts_seasonal_naive", "ts_drift")
#: Seasonal-period candidates (in cadence steps) for the autocorrelation
#: sweep — bounded so the estimate stays cost-flat on long series.
_TS_PERIOD_MAX_LAG = 60
#: Minimum resampled series length before a dominant period is claimed.
_TS_PERIOD_MIN_SERIES = 8


class _TSClassicUnavailable(Exception):
    """A TS classic arm's honest unavailable reason (never a run failure)."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _ts_entity_column(config, manifest):
    """The arms' entity column: the split's group key, else the first
    declared entity column (deterministic order), else None."""
    if manifest.group_column:
        return manifest.group_column
    return config.entity_columns[0] if config.entity_columns else None


def _ts_dominant_period(rows, manifest, target, deadline):
    """The observed dominant seasonal period, in SECONDS of time-axis ticks.

    Deterministic estimate: resample the target to the time axis's own
    cadence (the most common gap between consecutive distinct ticks; ties
    -> the smaller gap), average the target per tick across entities,
    then pick the lag in 2..min(60, len//4) whose autocorrelation of that
    series is highest (ties -> the smallest lag) — Rossmann's daily grid
    lands on the weekly 7. Bounded by ``_TS_PERIOD_MAX_LAG``; returns
    None when the series is too short or carries no usable variation.
    """
    ticks = set()
    for row in rows:
        parsed = _timestamp(row.get(manifest.time_column))
        if parsed is not None:
            ticks.add(parsed)
    ticks = sorted(ticks)
    if len(ticks) < _TS_PERIOD_MIN_SERIES:
        return None
    gaps = Counter(round(later - earlier, 6) for earlier, later in zip(ticks, ticks[1:]))
    cadence = min(gaps, key=lambda gap: (-gaps[gap], gap))
    if cadence <= 0:
        return None
    sums = defaultdict(float)
    counts = defaultdict(int)
    for row in rows:
        parsed = _timestamp(row.get(manifest.time_column))
        value = parse_dirty_numeric(row.get(target))
        if parsed is not None and value is not None:
            bucket = round((parsed - ticks[0]) / cadence)
            sums[bucket] += value
            counts[bucket] += 1
    series = np.array([sums[bucket] / counts[bucket] for bucket in range(int(round((ticks[-1] - ticks[0]) / cadence)) + 1)
                       if counts.get(bucket)])
    if len(series) < _TS_PERIOD_MIN_SERIES:
        return None
    if time.monotonic() >= deadline:
        raise TimeoutError("candidate exceeded the training budget")
    best_lag, best_correlation = None, -np.inf
    for lag in range(2, min(_TS_PERIOD_MAX_LAG, max(2, len(series) // 4)) + 1):
        left, right = series[:-lag], series[lag:]
        left = left - left.mean()
        right = right - right.mean()
        denominator = float(np.sqrt((left * left).sum() * (right * right).sum()))
        if denominator <= 0.0:
            continue
        correlation = float((left * right).sum()) / denominator
        if correlation > best_correlation:
            best_lag, best_correlation = lag, correlation
    if best_lag is None or not math.isfinite(best_correlation):
        return None
    return best_lag * cadence


def _ts_entity_key(row, entity_column):
    value = row.get(entity_column)
    return "" if value is None or str(value).strip() == "" else str(value)


def _fit_ts_classic(rows, manifest, config, values, candidate, deadline):
    """Fit one classic arm: per-entity target statistics over the partition.

    The model records the statistics (small, sorted, JSON-stable); the
    seasonal-naive arm records the observed period and reads its lag
    lookups from the HISTORY rows at predict time (the same strictly-past
    contract the ``lag`` derive op has — simultaneous rows are mutually
    invisible). Raises :class:`_TSClassicUnavailable` for the honest
    unavailable reasons instead of ever failing the run.
    """
    if time.monotonic() >= deadline:
        raise TimeoutError("candidate exceeded the training budget")
    if manifest.time_column is None:
        raise _TSClassicUnavailable("ts_not_chronological")
    entity_column = _ts_entity_column(config, manifest)
    if entity_column is None:
        raise _TSClassicUnavailable("ts_no_entity")
    grouped = defaultdict(list)
    for row, value in zip(rows, values):
        grouped[_ts_entity_key(row, entity_column)].append(float(value))
    fallback = float(np.mean(values))
    base = {"kind": "ts_classic", "task": config.task,
            "entity_column": entity_column, "time_column": manifest.time_column}
    if candidate == "ts_entity_mean":
        return {**base, "rule": "entity_mean",
                "stats": {key: float(np.mean(items)) for key, items in sorted(grouped.items())},
                "fallback": fallback}
    if candidate == "ts_entity_median":
        return {**base, "rule": "entity_median",
                "stats": {key: float(np.median(items)) for key, items in sorted(grouped.items())},
                "fallback": (float(np.median(values)))}
    if candidate == "ts_seasonal_naive":
        period = _ts_dominant_period(rows, manifest, manifest.target, deadline)
        if period is None:
            raise _TSClassicUnavailable("ts_period_unobserved")
        return {**base, "rule": "seasonal_naive", "period_ticks": float(period),
                "fallback": fallback}
    # ts_drift: per-entity (first tick, first value, last tick, last value)
    drift = {}
    for row, value in zip(rows, values):
        key = _ts_entity_key(row, entity_column)
        tick = _timestamp(row.get(manifest.time_column))
        if tick is None:
            continue
        entry = drift.setdefault(key, [tick, float(value), tick, float(value)])
        if tick < entry[0]:
            entry[0], entry[1] = tick, float(value)
        if tick > entry[2]:
            entry[2], entry[3] = tick, float(value)
    return {**base, "rule": "drift",
            "drift": {key: [float(item) for item in entry] for key, entry in sorted(drift.items())},
            "fallback": fallback}


def _ts_classic_predict(rows, history, model, manifest, config):
    """Predict one classic arm: statistics lookups + strictly-past lag reads.

    ``history`` (the fit/training partition, labels observed) seeds the
    seasonal-naive lookups; prediction rows are walked in order and each
    row may additionally read STRICTLY EARLIER prediction rows — the
    ``lag`` derive op's own causality contract.
    """
    rule = model["rule"]
    entity_column, time_column = model["entity_column"], model["time_column"]
    classification = model["task"] == "classification"
    if rule == "seasonal_naive":
        series = defaultdict(list)
        for row in history:
            key = _ts_entity_key(row, entity_column)
            tick = _timestamp(row.get(time_column))
            value = parse_dirty_numeric(row.get(manifest.target))
            if tick is not None and value is not None:
                series[key].append((tick, float(value)))
        for entries in series.values():
            entries.sort()
        predicted = []
        period = float(model["period_ticks"])
        for row in rows:
            key = _ts_entity_key(row, entity_column)
            tick = _timestamp(row.get(time_column))
            entries = series.get(key, [])
            if tick is None or not entries:
                predicted.append(model["fallback"])
                continue
            threshold = tick - period
            value = None
            low, high = 0, len(entries)
            while low < high:
                middle = (low + high) // 2
                if entries[middle][0] <= threshold:
                    low = middle + 1
                else:
                    high = middle
            if low:
                value = entries[low - 1][1]
            else:
                # No observation a full period old: degrade to the entity's
                # most recent value (the last-value naive), else the fallback.
                value = entries[-1][1]
            predicted.append(float(value))
            observed = parse_dirty_numeric(row.get(manifest.target))
            if observed is not None:
                # Keep the per-entity series sorted even when the scored
                # rows predate the history (predict_with_report on older
                # rows) — strictly-past lookups stay exact either way.
                entry = (tick, float(observed))
                if not entries or tick >= entries[-1][0]:
                    entries.append(entry)
                else:
                    from bisect import insort

                    insort(entries, entry)
        return np.array(predicted)
    stats = model.get("stats") or {}
    drift = model.get("drift") or {}
    predicted = []
    for row in rows:
        key = _ts_entity_key(row, entity_column)
        if rule == "drift":
            entry = drift.get(key)
            if entry is None:
                predicted.append(model["fallback"])
                continue
            first_tick, first_value, last_tick, last_value = entry
            tick = _timestamp(row.get(time_column))
            if tick is None:
                predicted.append(last_value)
                continue
            slope = ((last_value - first_value) / (last_tick - first_tick)
                     if last_tick > first_tick else 0.0)
            predicted.append(last_value + slope * (tick - last_tick))
        else:
            predicted.append(stats.get(key, model["fallback"]))
    predicted = np.array(predicted, dtype=float)
    if classification:
        # A drift extrapolation can leave [0, 1]; the lookup rules cannot.
        np.clip(predicted, 0.0, 1.0, out=predicted)
    return predicted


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


def _picked_logloss(picked):
    """Mean negative log-likelihood of the true-class picks (shared formula).

    Wave 8 (fix 5, KC12: "binary logloss not selectable, not reported — on
    the one competition whose metric IS logloss"): the multiclass scorer
    has always computed logloss with exactly this arithmetic (KC5 §3.2);
    the binary path now shares it — same clip constant, same mean — so the
    two paths can never disagree about the metric's definition.
    """
    return float(-np.mean(np.log(np.clip(picked, 1e-12, None))))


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
        "logloss": _picked_logloss(picked),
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

    Wave 12 C (fix 5, KC17): "smape" joins the regression choices — Web
    Traffic's metric, priced at ~2.4 sealed SMAPE points the rmspe proxy
    cost on that comp.
    """
    if config.task == "regression":
        default, allowed = "mae", ("mae", "rmse", "rmspe", "smape")
    elif labels is not None and len(labels) > 2:
        default, allowed = "logloss", ("logloss", "qwk")
    else:
        # Wave 8 (fix 5, KC12: "binary logloss not selectable, not
        # reported — on the one competition whose metric IS logloss"):
        # "logloss" joins the binary choices — Criteo's metric, computed by
        # the same shared formula the multiclass path already selects on.
        default, allowed = "brier", ("brier", "auc", "logloss")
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


def scores(values, predictions, task, *, decoded=None, include_logloss=False):
    """Score predictions against observed values.

    Wave 8 (fix 5, KC12): ``include_logloss`` adds the shared logloss
    (:func:`_picked_logloss`) to the BINARY score dict. Off by default so
    every historical binary report keeps its exact score-key set (the
    wave-3 pin: "binary score keys only"); the trainer's own pool, test,
    subgroup and replay calls pass it exactly when the resolved selection
    metric is ``logloss``, so selection, recorded scores and
    verify_training_run's re-scoring always agree. The multiclass path
    always carried logloss and ignores the flag.
    """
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
        # Wave 12 C (fix 5, KC17): smape joins the regression score set —
        # Web Traffic's metric, the ~2.4 sealed-points selection gap the
        # rmspe proxy priced on that comp (the proxy shipped the per-entity
        # median over the seasonal-naive the tool itself carried). Percent
        # scale (KC17's scoreboard), with the zero-denominator convention
        # the TS gates already use: a row where target and prediction are
        # both exactly 0 is a perfect zero (contributes 0, never 0/0).
        # Additive key: recorded metrics still replay.
        denominators = np.abs(values) + np.abs(predictions)
        safe = np.where(denominators > 0, denominators, 1.0)
        smape = float(np.mean(np.where(denominators > 0, 200.0 * errors / safe, 0.0)))
        return {"mae": float(np.mean(errors)), "rmse": float(np.sqrt(np.mean(errors ** 2))),
                "rmspe": rmspe, "smape": smape}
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
    if include_logloss:
        # Wave 8 (fix 5, KC12): the binary logloss, same formula the
        # multiclass scorer uses — the picked true-class probability.
        result["logloss"] = _picked_logloss(
            np.where(values == 1, probabilities, 1 - probabilities))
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
    closed forms — and for smape (wave 12 C, fix 5) a bounded deterministic
    two-stage grid (no closed form exists; the bracket and resolution are
    fixed constants, so the factor replays exactly).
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
    if metric == "smape":
        # Wave 12 C (fix 5, KC17): SMAPE has no closed-form minimizer over a
        # scalar factor, so the alignment is a bounded deterministic grid
        # search (coarse 101 points over [0.5, 1.5], then a 21-point refine
        # around the winner) — the same shrinkage family as rmspe, searched
        # instead of solved; the factor is recorded and replayed exactly
        # like the others. Degenerate constant predictions report None.
        if float(np.std(predictions)) <= 0.0:
            return None

        def _smape_of(factor: float) -> float:
            scaled = predictions * factor
            denominators = np.abs(values) + np.abs(scaled)
            terms = np.where(denominators > 0,
                             200.0 * np.abs(values - scaled) / np.where(denominators > 0, denominators, 1.0),
                             0.0)
            return float(np.mean(terms))

        grid = np.linspace(0.5, 1.5, 101)
        best = float(grid[int(np.argmin([_smape_of(float(f)) for f in grid]))])
        fine = np.linspace(max(0.5, best - 0.01), min(1.5, best + 0.01), 21)
        best = float(fine[int(np.argmin([_smape_of(float(f)) for f in fine]))])
        return {"kind": "smape_shrinkage", "factor": best}
    return None


def _apply_metric_alignment(predictions, alignment):
    """Replay the recorded alignment exactly: predictions + shift, or x factor."""
    if not alignment:
        return predictions
    if alignment.get("kind") == "median_shift":
        return np.asarray(predictions) + alignment["shift"]
    return np.asarray(predictions) * alignment["factor"]


def _inverse_target_transform(values, transform):
    """Map model-space predictions or targets back to the RAW space (wave 11
    fix A, KC15b/KC14c). ``"log1p"`` -> ``expm1`` — the exact inverse of the
    prep chain's log_transform(offset=1) (the recorded transform the config
    declares); every other value is the identity, so no-transform runs never
    touch their arrays. Applied at the run's OUTPUT boundary only — the pool
    fits and selects in the model's recorded target space."""
    if transform == "log1p":
        return np.expm1(np.asarray(values, dtype=float))
    return values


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


def _scaled_refit_params(cells, rounds=_LIGHTGBM_ROUNDS, leaves=_LIGHTGBM_LEAVES):
    """(rounds, leaves) for a refit of ``cells`` matrix cells (fix wave 7).

    Wave 8 (fix 7, KC15: "fixed 120 rounds × 31 leaves, single-threaded";
    KC12: "capacity still hardcoded"): the full tier is the CAPACITY
    KNOBS' configured values — the defaults are exactly the historical
    120/31, so the tiers still only ever scale BELOW the configured
    capacity, never above it.
    """
    if cells > _REFIT_SCALE_DEEP_CELLS:
        return (20, 15)
    if cells > _REFIT_SCALE_CELLS:
        return (40, 15)
    return (rounds, leaves)


def _plan_boost_refit(train_rows_count, fit_rows_count, inner_seconds, width, native, deadline,
                      rounds=_LIGHTGBM_ROUNDS, leaves=_LIGHTGBM_LEAVES):
    """Plan the LightGBM final refit: scaled params, or the inner-fit model.

    Called with the INNER-fit encoder state's matrix width (deterministic;
    the refit's own state can differ only in category fills, never in the
    plan), the measured inner-fit wall seconds, and the run deadline. When
    the scaled refit is still estimated to exceed the remaining budget,
    the plan falls back to the INNER-FIT model — the already-fitted
    candidate artifact, disclosed in the report and replayed by
    verify_training_run from the recorded mode. The default small-data
    plan (120/31, mode "full") changes nothing: no scaling, no fallback.

    Wave 8 (fix 7): the full tier is ``rounds``/``leaves`` — the capacity
    knobs' values, defaults 120/31 — so a knob-configured run's plan reads
    the same knobs the candidate fits ran at.

    Wave 8 (fix 8 — the W4-B Porto regression, wave-7-caused): the cell
    tier is TIME-AWARE now. Measured on the real Porto mirror: "~54,759,550
    matrix cells exceed the 20,000,000 cell tier, so the final refit ran
    40 rounds / 15 leaves instead of 120/31" while the run "finished in
    1704s with 1896s of budget unused" — sealed 0.28110 vs KC14's 0.29091
    (depth 94.7% vs 98.0%), "the tier is cell-count-based and time-blind
    ... Wave-7's CTP fix retroactively costs Porto ~1 Gini point of
    depth." Before any downscaling the FULL-CAPACITY refit is estimated
    from the inner fit's measured wall time (the inner fit already runs at
    full capacity) scaled by the train/inner row ratio with the
    conservative safety multiplier ``_REFIT_ESTIMATE_FACTOR`` (1.5 — the
    wave-7 constant, disclosed): when the estimate fits the remaining
    budget the refit KEEPS full capacity (decision ``time_headroom`` —
    Porto: KC14 proved 120/31 completes in 2379s total under a 3600s
    budget, so the regression disappears); only when it cannot does the
    wave-7 cell tier scale (decision ``cell_tier`` — KC14's CTP case,
    "200k×202 structurally unrunnable", keeps its fix). The estimate, the
    decision and the reason are recorded in the artifact's refit block
    and replayed verbatim by verify_training_run, so the fit-time
    decision may vary across machines or timing jitter without ever
    breaking replay determinism (the wave-7 decision-free-replay
    contract: the recorded decision is replayed, never re-decided).
    """
    cells = train_rows_count * width
    tier_rounds, tier_leaves = _scaled_refit_params(cells, rounds, leaves)
    plan = {"mode": "full", "rounds": tier_rounds, "leaves": tier_leaves, "cells": cells,
            "native": bool(native)}
    if (tier_rounds, tier_leaves) == (rounds, leaves):
        return plan
    remaining = deadline - time.monotonic()
    # Fix 8 (W4-B Porto): can the FULL-CAPACITY refit fit the remaining
    # budget? The inner candidate fit already ran at full capacity — its
    # measured wall time, scaled to the refit's row count with the same
    # conservative 1.5x safety multiple the scaled estimate uses, is the
    # estimate (the inner fit's wall seconds ride the plan call).
    full_estimate = (inner_seconds * (train_rows_count / max(1, fit_rows_count))
                     * _REFIT_ESTIMATE_FACTOR)
    plan["full_capacity_estimate_seconds"] = full_estimate
    if full_estimate < remaining:
        # The W4-B Porto case: cells over the tier, budget with headroom —
        # keep full capacity and record the time-based decision.
        plan.update(decision="time_headroom", rounds=rounds, leaves=leaves)
        return plan
    plan["decision"] = "cell_tier"
    estimate = (inner_seconds * (train_rows_count / max(1, fit_rows_count))
                * (tier_rounds / rounds) * (tier_leaves / leaves) * _REFIT_ESTIMATE_FACTOR)
    plan["estimated_seconds"] = estimate
    if estimate >= remaining:
        plan["mode"] = "inner_fit_fallback"
    return plan


def capacity_notice(config, refit_report, fallback_warning, joint_plan_warning,
                    joint_archived):
    """Wave 12 (B2, Panel-3 blocker #7): the TOP-OF-REPORT capacity disclosure.

    ANY refit capacity downgrade — the cell-tier scaling (``decision ==
    "cell_tier"``), the inner-fit fallback, the joint member plan's
    archives, or the final-refit timeout that ships the naive constant —
    becomes the report's FIRST block (``capacity_notice``), in addition to
    the existing warnings. KC12b's lesson: the Criteo 1M/2M rungs ran the
    20/15 cell-tier refit with a −0.036 AUC capacity cost that was never
    headlined; from this wave the downgrade is the first thing a reader
    sees, with the reason and the remedy in one line. ``None`` on every
    full-capacity run (including the ``time_headroom`` keep — that is the
    fix-8 SUCCESS, not a downgrade) — byte-identical reports there.
    """
    events: list[str] = []
    if refit_report is not None and refit_report.get("decision") == "cell_tier":
        tier = (_REFIT_SCALE_DEEP_CELLS if refit_report["rounds"] == 20
                else _REFIT_SCALE_CELLS)
        events.append(
            f"the final refit ran {refit_report['rounds']}/{refit_report['leaves']} "
            f"rounds/leaves instead of the configured {config.boosting_rounds}/"
            f"{config.boosting_leaves} because ~{refit_report['estimated_cells']:,} matrix "
            f"cells exceed the {tier:,} cell tier and the full-capacity estimate exceeded "
            f"the remaining budget_seconds={config.budget_seconds:g} (KC12b: this exact "
            f"silent downgrade cost −0.036 AUC at the Criteo 1M/2M rungs)"
        )
    if refit_report is not None and refit_report.get("mode") == "inner_fit_fallback":
        events.append(
            f"the final refit was SKIPPED — the scaled {refit_report['rounds']}/"
            f"{refit_report['leaves']} refit on ~{refit_report['estimated_cells']:,} matrix "
            f"cells was estimated to exceed the remaining budget_seconds="
            f"{config.budget_seconds:g}, so the run ships the INNER-FIT model (fitted on "
            "the inner-train partition, not the full training partition; KC14 CTP measured "
            "the structurally-unrunnable shape)"
        )
    if joint_plan_warning is not None:
        names = ", ".join(sorted(joint_archived)) or "some"
        events.append(
            f"ensemble member refits were planned jointly against the remaining "
            f"budget_seconds={config.budget_seconds:g} and archived member(s) [{names}] "
            "without a full-capacity refit (KC12c: under a binding budget the plan archives "
            "members rather than destroying the selected member's capacity)"
        )
    if fallback_warning is not None:
        events.append(
            f"the selected model's final refit TIMED OUT against "
            f"budget_seconds={config.budget_seconds:g} — the shipped model is the naive "
            "constant (the sealed test scores are for a constant)"
        )
    if not events:
        return None
    return (
        "CAPACITY NOTICE: " + "; ".join(events)
        + " — raise budget_seconds (or reduce features) to restore full capacity"
    )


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
#: Fix wave 4/7: the derived operations that read more than one column (the
#: single-column default covers the rest). Wave 12 C: ``concat_values`` takes
#: a 2-3 column (lo, hi) range (the 2/3-way concat interaction).
_DERIVED_COLUMN_COUNTS = {"difference": 2, "abs_datetime_difference": 2, "haversine": 4,
                          "concat_values": (2, 3)}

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
            length_ok = (count[0] <= len(spec.columns) <= count[1]
                         if isinstance(count, tuple) else len(spec.columns) == count)
            valid = (spec.name not in names and length_ok
                     and set(spec.columns).issubset(
                         set(config.features)
                         | ({manifest.time_column} if spec.operation in _DATETIME_SOURCE_OPERATIONS else set())
                     )
                     and not set(spec.columns).intersection(prohibited | {manifest.target, manifest.group_column}))
        if not valid:
            raise ValueError(f"invalid or unavailable inputs for derived feature {spec.name!r}")
        names.add(spec.name)
    # Wave 12 C (fix 1): the frequency-encode columns must be training
    # features — the count map is an extra numeric VIEW of a matrix column,
    # never a silent new feature.
    if unknown_counts := set(config.frequency_encode) - set(config.features):
        raise ValueError(
            f"frequency_encode columns must be training features: {sorted(unknown_counts)} "
            "(KC14 §CTP: +0.01236 AUC from count features — they are views of features, "
            "not new sources)"
        )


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


def _variance_share(keys, y):
    """Correlation ratio (eta-squared) of y across the given level keys —
    the between-level variance share, 0.0 when y has no variance. The
    deterministic univariate association for categorical candidates (works
    for binary 0/1 targets, continuous targets and multiclass codes alike)."""
    y = np.asarray(y, dtype=float)
    if len(y) < 2 or float(np.var(y)) <= 0.0:
        return 0.0
    buckets: dict[str, list[float]] = {}
    for key, value in zip(keys, y):
        buckets.setdefault(str(key), []).append(float(value))
    grand = float(np.mean(y))
    between = sum(len(block) * (sum(block) / len(block) - grand) ** 2 for block in buckets.values())
    return float(between / (len(y) * float(np.var(y))))


def _absolute_correlation(x, y):
    """|Pearson r| over the pairwise-complete rows; 0.0 when undefined."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = ~(np.isnan(x) | np.isnan(y))
    if keep.sum() < 2:
        return 0.0
    xv, yv = x[keep], y[keep]
    if float(np.std(xv)) <= 0.0 or float(np.std(yv)) <= 0.0:
        return 0.0
    return float(abs(np.corrcoef(xv, yv)[0, 1]))


#: The candidate-generation cap (OpenFE's discipline: bounded, disclosed
#: generation — the pruning then reduces to the config's budget).
_INTERACTION_CANDIDATE_CAP = 200


def _search_interactions(fit, validation, y_valid, manifest, config):
    """The budgeted interaction search (wave 12 C, fix 3 — R2 §7 build #3).

    OpenFE-style coarse pruning, ALL inside the inner split (the sealed test
    is never touched): candidates are generated from the declared features
    with the encoder's own typing rule (categorical 2-way concat pairs,
    numeric x,/ pairs; generation capped at
    :data:`_INTERACTION_CANDIDATE_CAP`), each is built on the
    INNER-VALIDATION rows with the same pure row functions the derived path
    uses, scored by a deterministic univariate association (variance share
    for concat levels, |Pearson r| for arithmetic pairs — the coarse filter
    OpenFE prunes with model fits; ours is cheaper and disclosed as such),
    and the top ``config.interaction_search`` survivors become derived
    features riding the pool arms. Recorded in the report; decision-free
    replay (the survivors ride the artifact's derived list).

    Returns ``(block, survivors)`` — the disclosure block (generated /
    evaluated / kept / budget / basis / survivors with their scores) and
    the survivor Feature specs.
    """
    categorical: list[str] = []
    numeric: list[str] = []
    for column in config.features:
        observed = [row.get(column) for row in fit if row.get(column) is not None]
        if not observed:
            continue
        parsed = [value for value in observed if parse_dirty_numeric(value) is not None]
        # The encoder's own routing threshold (>= 85% numeric-parse).
        (numeric if len(parsed) >= 0.85 * len(observed) else categorical).append(column)
    candidates: list[tuple[str, tuple[str, str], str]] = []
    for index, first in enumerate(categorical):
        for second in categorical[index + 1:]:
            candidates.append((f"{first}__cat__{second}", (first, second), "concat_values"))
    for index, first in enumerate(numeric):
        for second in numeric[index + 1:]:
            candidates.append((f"{first}__x__{second}", (first, second), "multiply"))
            candidates.append((f"{first}__div__{second}", (first, second), "divide"))
    truncated = len(candidates) > _INTERACTION_CANDIDATE_CAP
    candidates = candidates[:_INTERACTION_CANDIDATE_CAP]
    scored: list[tuple[float, str, tuple[str, str], str]] = []
    for name, columns, operation in candidates:
        spec = Feature(name=name, operation=operation, columns=list(columns))
        built = _derive(validation, manifest, [spec])
        values = [row[spec.name] for row in built]
        if operation == "concat_values":
            score = _variance_share(values, y_valid)
        else:
            score = _absolute_correlation(values, y_valid)
        scored.append((float(score), name, columns, operation))
    # Rank: score desc, then candidate order (stable). The budget is the
    # SURVIVOR count (OpenFE's pruning output, not its input).
    scored.sort(key=lambda entry: (-entry[0], entry[1]))
    budget = min(config.interaction_search, 12 - len(config.derived))
    survivors: list[Feature] = []
    for score, name, columns, operation in scored[:max(0, budget)]:
        if name in manifest.columns or score <= 0.0:
            continue  # never shadow a real column; never keep a zero-signal candidate
        survivors.append(Feature(name=name, operation=operation, columns=list(columns)))
    block = {
        "generated_candidates": len(candidates),
        "evaluated": len(scored),
        "kept": len(survivors),
        "budget": config.interaction_search,
        "candidate_cap": _INTERACTION_CANDIDATE_CAP,
        "candidates_truncated": truncated,
        "basis": ("univariate association on the inner-validation rows only (variance share "
                  "for concat levels, |Pearson r| for arithmetic pairs) — OpenFE-style coarse "
                  "pruning inside the inner split; the sealed test is never consulted"),
        "survivors": [{"name": spec.name, "operation": spec.operation,
                       "columns": list(spec.columns),
                       "score": next(entry[0] for entry in scored if entry[1] == spec.name)}
                      for spec in survivors],
    }
    return block, survivors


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


#: (The pinned capacity constants live above TrainingConfig — wave 8 made
#: them the ``boosting_rounds``/``boosting_leaves`` defaults.)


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

    Wave 10 (fix 2, the w5-criteo code-reading finding): the XGB arm joins
    the resolution. "_resolve_native is lightgbm-only — the XGB arm rides
    the one-hot matrix while lightgbm gets the code-mapped matrix" meant
    XGB training on Criteo 1M's 469-col one-hot matrix while lightgbm
    trained on the 79-col code-mapped one. One consistent encoder choice
    per run: BOTH boosting arms resolve identically, and the arbitration
    (whichever boosting arm runs it) decides for the whole run.
    """
    if candidate not in ("lightgbm", "xgboost") or not config.native_categorical:
        return False
    if not any(info["kind"] == "categorical" and "codes" in info for info in state.values()):
        return False
    return config.categorical_strategy != "onehot"


def _fit_arbitrated_categorical(fit, validation, y_valid, manifest, config, features, labels,
                                deadline, metric, scoring_task, candidate="lightgbm"):
    """Fit the categorical paths on the inner split; the better inner metric
    wins (fix wave 7, KC14 — "arbitration logic, not a fixed default").

    KC14 measured ``native_categorical=True`` as a per-dataset trap: Porto
    −0.0243 Gini vs one-hot on identical folds, Amazon +0.016 AUC. The
    arbitration resolves it per dataset, validation-only: the paths fit on
    the inner-train rows over ONE shared encoder pass, scored on the
    inner-validation rows, the better inner metric wins (ties and
    single-path timeouts go one-hot — the simpler, historically default
    matrix). Returns ``(arbitration, model, state, predictions, metrics)``
    for the winning arm; ``arbitration`` is None when there is nothing to
    arbitrate (no code maps and no TE arm — every path is the same one-hot
    matrix).

    Wave 10 (fix 2, w5-criteo): the arbitration IS the run's encoder
    decision. With lightgbm in the pool the lightgbm candidate arbitrates
    (the wave-7 contract, byte-identical); when it is absent the XGB arm
    carries the same arbitration over its own two paths — and either way
    the verdict binds BOTH boosting arms' fits and refits (one consistent
    encoder choice per run). A path that cannot fit at all (the XGB native
    path without pandas) loses like a timeout would, with its reason
    disclosed in the arbitration record.

    Wave 12 C (fix 2, R2 §7 build #2): ``config.target_encode`` adds the
    THIRD arm — every categorical column as its OOF-TE numeric view
    (sklearn's TargetEncoder regime) — so the inner split decides TE-column
    vs native vs one-hot, never a default. The TE arm exists whenever
    categorical columns exist (TE does not need code maps), so a run with
    ``target_encode=True`` and no code maps still arbitrates (te vs
    one-hot). Ties prefer one-hot, then native, then te (the simpler,
    historically default matrices first); the record carries each arm's
    inner score and the §2.4 contract block (folds, seed, group columns,
    smoothing) so the arbitration is auditable and replayable.
    """
    train_set = _derive(fit, manifest, features)
    y_fit, _ = _target(fit, manifest.target, config.task, labels)
    state = _fit_encoder(train_set, config.features + [item.name for item in features],
                        config.sentinels, entities=_entity_columns(config, manifest),
                        counts=config.frequency_encode, te=config.target_encode, y=y_fit,
                        group_columns=_entity_columns(config, manifest),
                        folds=config.te_folds, seed=manifest.seed)
    any_categorical = any(info["kind"] == "categorical" for info in state.values())
    has_code_maps = any(info["kind"] == "categorical" and "codes" in info for info in state.values())
    te_arm = config.target_encode and any_categorical
    if not has_code_maps and not te_arm:
        model, state = _fit_model(fit, manifest, config, features, labels, deadline,
                                  candidate, native=False, encoder_state=state)
        predictions = _partition_predictions(validation, fit, manifest, config, features, model, state)
        return None, model, state, predictions, scores(
            y_valid, predictions, scoring_task, include_logloss=(metric == "logloss"))
    arms: dict[str, tuple | None] = {}
    arm_failures: dict[str, str] = {}
    # Deterministic arm order (fit order); the winner walk below prefers
    # onehot > native > te on ties.
    verdicts = ([("native")] if has_code_maps else []) + ["onehot"] + (["te"] if te_arm else [])
    for verdict in verdicts:
        try:
            model, arm_state = _fit_model(fit, manifest, config, features, labels, deadline,
                                           candidate, native=(verdict == "native"),
                                           te=(verdict == "te"),
                                           encoder_state=state)
            predictions = _partition_predictions(validation, fit, manifest, config, features,
                                                  model, arm_state)
            arms[verdict] = (model, arm_state, predictions,
                             scores(y_valid, predictions, scoring_task,
                                    include_logloss=(metric == "logloss")))
        except TimeoutError:
            arms[verdict] = None
            arm_failures[verdict] = "timed out at the run budget"
        except _XGBoostNativeUnavailable as exc:
            arms[verdict] = None
            arm_failures[verdict] = exc.reason
    if not any(arms.get(verdict) is not None for verdict in verdicts):
        completed = "; ".join(f"{verdict} path {arm_failures.get(verdict, 'did not complete')}"
                              for verdict in verdicts)
        if arm_failures and all(reason.startswith("timed out")
                                for reason in arm_failures.values()):
            raise TimeoutError(f"all categorical paths exceeded the training budget ({completed})")
        raise TimeoutError(f"all categorical paths failed to fit: {completed}")
    evidence = ("KC14: native_categorical=True is a per-dataset trap — Porto measured "
                "-0.0243 Gini vs one-hot on identical folds, Amazon +0.016 AUC — so "
                "auto arbitrates on the inner split, validation-only")
    # The winner walk (wave 12 C generalizes the two-way tie rule): preference
    # order onehot > native > te on TIES (the simpler, historically default
    # matrices first); a later arm wins only by STRICTLY improving the inner
    # metric — for the two code-map arms this is byte-identical to the
    # historical "native if improves else one-hot".
    winner = None
    for verdict in ("onehot", "native", "te"):
        if arms.get(verdict) is None:
            continue
        if winner is None or _selection_improves(arms[verdict][3].get(metric),
                                                 arms[winner][3].get(metric), metric):
            winner = verdict
    losers = [f"the {verdict} path {arm_failures.get(verdict, 'did not complete')}"
              for verdict in verdicts if arms.get(verdict) is None]
    if losers:
        reason = "; ".join(losers) + f"; the {winner} path completed"
    else:
        played = ", ".join(f"{verdict} {arms[verdict][3].get(metric)!r}"
                           for verdict in verdicts if verdict in arms)
        reason = (f"inner {metric}: {played} "
                  f"({metric} {'higher' if metric in _SELECTION_HIGHER_IS_BETTER else 'lower'} wins)")
    arbitration = {"winner": winner, "selection_metric": metric, "reason": reason,
                   "evidence": evidence,
                   "native_inner": (arms["native"][3].get(metric) if arms.get("native") else None),
                   "onehot_inner": (arms["onehot"][3].get(metric) if arms.get("onehot") else None),
                   # Wave 12 C (fix 2): the TE arm's evidence + the §2.4
                   # contract record — smoothing, folds, fold seed and group
                   # columns — so the arbitration is auditable and the OOF
                   # values replay byte-identically from the encoder state.
                   "te_inner": (arms["te"][3].get(metric) if arms.get("te") else None),
                   "te_contract": ({"oof": True, "folds": config.te_folds, "seed": manifest.seed,
                                    "group": sorted(_entity_columns(config, manifest)) or None,
                                    "smooth": "auto",
                                    "evidence": ("entity-grouped OOF folds, empirical-Bayes smoothing, "
                                                 "prior fallback (R2 2.4); a global fit is refused — "
                                                 "in-loop target encoding inflated ROC-AUC by +2.42 "
                                                 "points on average (95% CI 0.62-4.89; Sharma 2026, "
                                                 "arXiv:2611.18598)")}
                                if "te" in verdicts else None)}
    model, arm_state, predictions, metrics = arms[winner]
    return arbitration, model, arm_state, predictions, metrics


def _fit_model(train, manifest, config, derived, labels, deadline, candidate="linear", *,
               native=None, encoder_state=None, rounds=None, leaves=None, seed=None, te=False):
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
      the paths over ONE encoder pass; the state is path-independent).
    * ``rounds``/``leaves`` — budget-scaled LightGBM refit parameters
      (KC14 CTP/KC12); None keeps the pinned 120/31.

    Wave 8:

    * ``rounds``/``leaves`` None now resolve to the CAPACITY KNOBS
      (config.boosting_rounds / config.boosting_leaves, fix 7 — KC15:
      "fixed 120 rounds × 31 leaves"; KC12: "capacity still hardcoded"),
      whose defaults ARE the historical 120/31, so every default run is
      byte-identical.
    * ``seed`` (fix 3) — the bagging member seed; None keeps manifest.seed
      (the _fit_boosting convention).
    * the candidates ``xgboost`` (fix 1) and ``random_forest`` (fix 2)
      join the dispatch, and the ``ts_*`` classics (fix 4) skip the matrix
      entirely — they are pure per-entity statistics arms.

    Wave 12 C:

    * ``te`` — the TE arbitration verdict (fix 2): build the matrix in TE
      mode (categorical columns as their OOF-TE numeric views) and stamp the
      model with ``te_encoded`` so every predict path rebuilds it. Exclusive
      with the native path (the modes are onehot/native/te).
    * the encoder pass carries the frequency maps (``config.frequency_encode``)
      and, for the TE arm, the OOF maps (``config.target_encode``); the
      linear arms fit on the arm-scoped scaled matrix when
      ``config.scale_features`` is set (fix 4) and carry the frozen scaler
      in the model artifact.
    """
    y_train, _ = _target(train, manifest.target, config.task, labels)
    if candidate in _TS_CLASSIC_CANDIDATES:
        # Fix 4 (KC15): no design matrix — per-entity target statistics.
        return _fit_ts_classic(train, manifest, config, y_train, candidate, deadline), {}
    seed = manifest.seed if seed is None else seed
    train_set = _derive(train, manifest, derived)
    columns = config.features + [item.name for item in derived]
    # Wave 12 C (fix 2): the TE maps are computed only for the arms that can
    # read them (the boosting candidates — the te matrix is their arbitration
    # arm); the linear/RF arms keep their historical states untouched and
    # never pay the OOF cost.
    te_wanted = bool(config.target_encode) and candidate in ("lightgbm", "xgboost")
    state = (encoder_state if encoder_state is not None
              else _fit_encoder(train_set, columns, config.sentinels,
                                entities=_entity_columns(config, manifest),
                                counts=config.frequency_encode,
                                te=te_wanted, y=y_train,
                                group_columns=_entity_columns(config, manifest),
                                folds=config.te_folds, seed=manifest.seed))
    kind = "logistic" if config.task == "classification" else "linear"
    # Fix wave 3 (KC5 §3.7): the boosted candidates read integer-coded and
    # string-coded (wave 8, KC12) categorical columns natively (code columns
    # + categorical_feature) when the encoder produced code maps and the
    # config allows it; every other candidate keeps the one-hot treatment
    # from the same encoder state. Wave 10 (fix 2, w5-criteo): BOTH boosting
    # arms resolve the flag — the XGB arm no longer rides the one-hot
    # matrix while lightgbm gets the code-mapped one.
    # Wave 12 C (fix 2): the TE verdict pre-empts the native path — the
    # modes are exclusive (onehot / native / te).
    te_flag = bool(te) and any(info.get("te") is not None for info in state.values())
    if te_flag:
        native_flag = False
    elif candidate in ("lightgbm", "xgboost"):
        native_flag = (bool(native) if native is not None
                       else _resolve_native(candidate, config, state))
    else:
        native_flag = False
    matrix = _matrix(train_set, state, config.sentinels, native=native_flag,
                     te=te_flag, oof=True)
    scaler = None
    if candidate in ("linear", "linear_cv") and config.scale_features != "none":
        # Wave 12 C (fix 4): the arm-scoped scaling — fitted on THIS training
        # matrix only (never validation/test), frozen in the model artifact,
        # replayed by every predict path via _predict's scaler hook. The
        # GBM/RF arms never reach this branch (Jahrer [V]: "for lightgbm/xgb
        # it does not matter").
        scaler = _fit_scaler(matrix, config.scale_features)
        matrix = _apply_scaler(matrix, scaler)
    if candidate == "lightgbm":
        model = _fit_boosting(matrix, y_train, config.task, seed, deadline,
                              **_boosting_params(config, labels),
                              categorical_feature=_categorical_feature(state, native_flag),
                              rounds=config.boosting_rounds if rounds is None else rounds,
                              leaves=config.boosting_leaves if leaves is None else leaves)
    elif candidate == "xgboost":
        # Fix 1 (wave 8) kept the XGB arm on the one-hot matrix ("the native
        # code-column path is the LightGBM candidate's own contract") — the
        # w5-criteo code reading measured what that asymmetry cost on Criteo
        # 1M: XGB trained on 469 cols while lightgbm got 79. Wave 10 (fix 2)
        # makes the arm consume the SAME code-mapped matrix the lightgbm
        # native path builds — one consistent encoder choice per run — while
        # the capacity knobs still mirror the LightGBM arm's round count and
        # leaf count.
        model = _fit_xgboost(matrix, y_train, config.task, seed, deadline,
                             **_xgboost_params(config, labels),
                             rounds=config.boosting_rounds if rounds is None else rounds,
                             leaves=config.boosting_leaves if leaves is None else leaves,
                             categorical_feature=_categorical_feature(state, native_flag),
                             categorical_levels=(
                                 [int(info["missing_code"]) + 1
                                  for _, info, mode, _ in _categorical_plan(state, native_flag)
                                  if mode == "native"] if native_flag else None))
    elif candidate == "random_forest":
        # Fix 2 (wave 8): the bagging-family arm — same matrix, same
        # inner-selection competition, fixed disclosed constants.
        model = _fit_random_forest(matrix, y_train, config.task, seed, deadline)
    elif candidate == "linear_cv":
        model = _fit_ridge_cv(matrix, y_train, deadline)
    else:
        model = _fit(matrix, y_train, kind, deadline)
    if scaler is not None:
        model["scaler"] = scaler
    if te_flag:
        # The TE-mode stamp: every predict path rebuilds the OOF-TE-valued
        # matrix from this marker exactly like the native stamp rebuilds the
        # code-column one (verify_training_run's artifact equality binds it).
        model["te_encoded"] = True
    return model, state


def _partition_predictions(rows, history, manifest, config, derived, model, state):
    # Wave 8 (fix 4): the ts_classic arms read raw rows (entity/time/target
    # lookups over the history partition), never a design matrix.
    if model.get("kind") == "ts_classic":
        return _ts_classic_predict(rows, history, model, manifest, config)
    transformed = _subset(rows, range(len(rows)), history, manifest, derived)
    # Native-categorical lightgbm models (KC5 §3.7) carry their code-column
    # stamp, so every caller — replay, monitor, predict — rebuilds the exact
    # matrix the model was fitted on without extra plumbing. Wave 12 C (fix
    # 2): the TE-mode stamp rebuilds the OOF-TE-valued matrix the same way
    # (validation/test rows read the full-fit map — the legal serving
    # asymmetry; a scaler-stamped model scales inside _predict).
    te_stamp = bool(model.get("te_encoded"))
    return _predict(_matrix(transformed, state, config.sentinels,
                            native=bool(model.get("categorical")) and not te_stamp,
                            te=te_stamp), model)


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


# --- Wave 11 (fix B, KC12c: the budget wall, three ways #3) — the joint
# member-refit budget plan ----------------------------------------------
#
# KC12c rung (b) measured the shipped contract's failure mode verbatim:
# "member refits serialize in pool order with NO JOINT BUDGET PLAN — the
# linear member's refit ate the headroom and the SELECTED lightgbm member
# fell to 20/15 → 0.4642→0.5109. Under a binding budget the blend tier
# doesn't just fail — it destroys the selected member's capacity." The fix
# plans ALL member refits jointly before any runs: members prioritize by
# the tier's weights (the blend weights fitted on the members' inner-OOF
# predictions — the same validation-only inputs the post-refit fit always
# read — bagging's uniform replicates, stack's pool order), each member is
# estimated from the SHARED full-capacity model (its own measured inner-fit
# wall seconds scaled to the training partition with the wave-7 1.5x
# safety multiple), and when the remaining budget cannot afford every
# member at full capacity the plan refits the top-weight members at FULL
# CAPACITY and ARCHIVES the rest with the recorded reason — the SELECTED
# member always claims first, so it is never downgraded to fund an archive.


def _plan_member_refits(member_specs, weights, selected, train_rows, inner_rows,
                        fit_seconds, deadline):
    """Plan the ensemble member refits JOINTLY (wave 11 fix B, KC12c).

    Returns ``(order, admissions, remaining)``: ``order`` is the EXECUTION
    order (indices into ``member_specs`` — the SELECTED member first, then
    the tier weights highest-first with the pool order breaking ties), and
    ``admissions[i]`` is member ``i``'s plan record — ``{"mode": "full",
    "priority": p}`` when the plan affords its full-capacity refit, or
    ``{"mode": "archived", "reason": "joint_member_budget_plan",
    "priority": p, "estimate_seconds": e}`` when it cannot. Members with a
    zero estimate (the naive constant) are always free. Deterministic in
    the weights, the recorded fit seconds and the clock read at plan time;
    the recorded plan is disclosure — the REPLAY reads each member's mode,
    never re-plans.
    """
    members = len(member_specs)
    row_ratio = train_rows / max(1, inner_rows)
    estimates = [fit_seconds.get(name, 0.0) * row_ratio * _REFIT_ESTIMATE_FACTOR
                 for name, _ in member_specs]
    remaining = deadline - time.monotonic()
    priority_weights = weights if weights is not None else [1.0] * members
    order = sorted(range(members), key=lambda index: (-priority_weights[index], index))
    selected_index = next((index for index, (name, _) in enumerate(member_specs)
                           if name == selected), None)
    if selected_index is not None:
        # The hard constraint (KC12c): the SELECTED member claims first and
        # is never downgraded to fund another member's archive.
        order = [selected_index] + [index for index in order if index != selected_index]
    admissions = {}
    reserved = 0.0
    for rank, index in enumerate(order):
        estimate = estimates[index]
        if estimate <= 0.0 or index == order[0] or reserved + estimate <= remaining:
            admissions[index] = {"mode": "full", "priority": rank}
            reserved += estimate
        else:
            admissions[index] = {"mode": "archived", "reason": "joint_member_budget_plan",
                                "priority": rank, "estimate_seconds": estimate}
    return order, admissions, remaining


def _verdict_flags(run_verdict, name, config, encoder_state):
    """(native, te) booleans for the run's encoder verdict (wave 12 C).

    ``run_verdict`` is the arbitration winner verbatim ("native" | "onehot"
    | "te") or None (no arbitration ran — the wave-3 resolution applies).
    """
    if name not in ("lightgbm", "xgboost"):
        return None, False
    if run_verdict is None:
        return _resolve_native(name, config, encoder_state), False
    return run_verdict == "native", run_verdict == "te"


def _archived_ensemble_member(name, manifest, config, archives, variants, run_verdict, plan):
    """The joint budget plan's archived member record (wave 11 fix B).

    The recorded inner-fit model ships with the RECORDED REASON — the plan
    decided the remaining budget cannot afford this member's full-capacity
    refit after the higher-priority members, and unlike the wave-7 cell
    tier it never downgrades the SELECTED member's capacity to spread what
    is left. The record matches the wave-8 archived shape (mode "archived",
    the manifest seed the inner fit ran with) so verify_training_run's
    inner-partition replay handles it unchanged.
    """
    native, _te = _verdict_flags(run_verdict, name, config, archives[name][1])
    return {"candidate": name, "derived": [item.model_dump() for item in variants[name]],
            "mode": "archived", "seed": manifest.seed, "rounds": None, "leaves": None,
            "native": (bool(native) if native is not None else None), "plan": plan,
            "model": archives[name][0], "encoder": archives[name][1]}


def _ensemble_member_refit(name, member_seed, train, fit, manifest, config, labels,
                           deadline, archives, fit_seconds, run_verdict, variants):
    """Refit one ensemble member on the full training partition (wave 8 fix 3).

    The members are the standard final-refit contract — bagging's "N
    seed-replicate refits of the selected arm" and the blend/stack members'
    base models both see all the training data, exactly like the single-arm
    refit always has; the ENSEMBLING DECISION itself (weights/coefficients)
    is fitted by the caller on the members' INNER-VALIDATION predictions
    only. Returns the member record the artifact carries: the replay
    essentials (``mode`` "full" | "archived", effective ``seed``,
    ``rounds``/``leaves``/``native`` for the boosted arms) plus the
    member's ``model``/``encoder``/``derived`` and its (informational)
    LightGBM ``plan``. A member whose refit cannot afford the remaining
    budget — or whose plan already fell to the wave-7 budget fallback —
    ships the ARCHIVED inner-fit model (mode "archived", the
    inner_fit_fallback precedent), disclosed per member.

    Wave 10 (fix 2, w5-criteo): ``run_verdict`` is the run's encoder
    decision — BOTH boosting arms' member refits ride it (one consistent
    encoder choice per run); without an arbitration the wave-3 resolution
    rules apply identically to both arms. Wave 12 C (fix 2): the verdict
    is the arbitration winner string ("native" | "onehot" | "te") — the
    "te" member refits rebuild the OOF-TE matrix.
    """
    derived = variants[name]
    record = {"candidate": name, "derived": [item.model_dump() for item in derived]}
    plan = None
    native, te_flag = _verdict_flags(run_verdict, name, config, archives[name][1])
    if name == "lightgbm":
        plan = _plan_boost_refit(
            len(train), len(fit), fit_seconds.get(name, 0.0),
            _matrix_width(archives[name][1], bool(native), te_flag), bool(native), deadline,
            config.boosting_rounds, config.boosting_leaves)
        if plan["mode"] == "inner_fit_fallback":
            # The wave-7 budget fallback, per member: ship the archived
            # inner-fit model (the exact thing the single-arm path ships).
            record.update(mode="archived", seed=manifest.seed, rounds=None, leaves=None,
                          native=bool(native), plan=plan,
                          model=archives[name][0], encoder=archives[name][1])
            return record
    if plan is not None and plan["mode"] == "full" and (plan["rounds"], plan["leaves"]) != (
            config.boosting_rounds, config.boosting_leaves):
        rounds, leaves = plan["rounds"], plan["leaves"]
    elif name == "xgboost":
        rounds, leaves = config.boosting_rounds, config.boosting_leaves
    else:
        rounds = leaves = None
    try:
        model, state = _fit_model(train, manifest, config, derived, labels, deadline, name,
                                   native=native, te=te_flag, rounds=rounds, leaves=leaves,
                                   seed=member_seed)
        record.update(mode="full", seed=member_seed, rounds=rounds, leaves=leaves,
                      native=(bool(native) if native is not None else None), plan=plan,
                      model=model, encoder=state)
    except TimeoutError:
        # The member cannot afford its refit: the archived inner-fit model
        # (seed = the manifest seed it was fitted with) carries it.
        record.update(mode="archived", seed=manifest.seed, rounds=None, leaves=None,
                      native=(bool(native) if native is not None else None), plan=plan,
                      model=archives[name][0], encoder=archives[name][1])
    return record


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

    Wave 8 (the model-families batch — every knob defaults to the current
    behavior, byte-identical): ``boosting_xgb`` adds the deterministic
    XGBoost arm (unavailable-graceful without the optional extra — KC12:
    "winner-side XGB variants we can't express"); ``random_forest`` adds
    the scikit-learn bagging-family arm (KC14: the CTP stack's RF; Allstate
    2nd: "no innate hierarchy"); ``ensemble_bagging``/``ensemble_blend``/
    ``ensemble_stack`` add the three validation-only ensembling tiers
    (KC13b: "the remaining 0.0042 is ensembling"; Porto 1st: 6-model
    blend; Allstate 1st: 81 stacked), mutually exclusive, all recorded in
    the artifact and replayed byte-identically by verify_training_run;
    ``timeseries_classics`` adds the per-entity mean/median,
    seasonal-naive and drift arms to the trainer's timeseries path (KC15:
    a per-store-mean lookup scored 0.2916 RMSPE where the raw-feature arms
    scored 0.4102 — "the classics would have been SELECTED"); ``logloss``
    joins the binary selection metrics (KC12: "binary logloss not
    selectable — on the one competition whose metric IS logloss");
    ``boosting_rounds``/``boosting_leaves`` unpin the boosted capacity
    (KC15: "fixed 120 rounds × 31 leaves"); and the final-refit cell tier
    is time-aware — the full-capacity estimate runs before any
    downscaling (the W4-B Porto regression: ~54.76M cells tripped the 20M
    tier with 1896s of the 3600s budget unused, the refit scaled to 40/15
    anyway and sealed 0.28110 vs KC14's 0.29091 — the wave-7-caused
    regression).

    Wave 12 (B2 — the budget-honest default, Panel-3 blocker #7): an UNSET
    ``budget_seconds`` resolves to the deterministic row-scaled ladder
    (:func:`default_budget_seconds` — small data 600s up to the 14400 cap),
    disclosed as the first warnings item and recorded in the config dump;
    explicit budgets are honored exactly as before (byte-identical). ANY
    refit capacity downgrade now also becomes the report's FIRST block —
    ``capacity_notice`` (``"CAPACITY NOTICE: the final refit ran 40/15 not
    120/31 because ..."``) — in addition to the existing warnings: KC12b
    measured the silent 20/15 cell-tier cost at −0.036 AUC on the Criteo
    1M/2M rungs; the key is absent on every full-capacity run.

    Wave 11 (the trainer-fixes batch — every default keeps the current
    behavior, byte-identical): ``target_transform`` records a prep-chain
    log1p target (KC15b/KC14c) — the run's sealed predictions, sealed
    scores, deployed predict path and metric alignment move to the
    metric's NATURAL raw space via expm1; the ensemble member refits are
    planned JOINTLY against the remaining budget (KC12c rung (b) — the
    members prioritize by tier weight with the SELECTED member claiming
    first, and members the plan cannot afford at full capacity archive
    with the recorded reason instead of eating the headroom); and
    ``write_training_run``/``load_training_run`` implement the
    artifact-slim sidecar contract (KC12c — serialized models over 50MB
    leave the run JSON for sha256-verified side files that verify and
    predict load exactly like inline models).
    """
    verify_split_manifest(manifest, rows)
    # Wave 12 (B2, Panel-3 blocker #7): resolve an UNSET budget to the
    # row-scaled ladder before anything reads it (the deadline, the
    # warnings, the refit plan, the artifact's config dump). Explicit
    # budgets pass through untouched — byte-identical runs; a defaulted
    # run discloses the resolved value (the ladder warning below + the
    # recorded config dump).
    budget_defaulted = config.budget_seconds is None
    if budget_defaulted:
        config = resolve_default_budget(config, len(rows))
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
    if config.task == "classification" and config.target_transform != "none":
        # Wave 11 (fix A): the recorded target transform is a regression
        # option — a log1p probability has no expm1 output contract. Loud
        # before any pre-work, the same contract as metric_alignment.
        raise ValueError(
            "target_transform is a regression option: the recorded log1p target (the prep "
            "chain's log_transform(offset=1)) describes a regression target's space — "
            "classification probabilities have no inverse-transformed output contract "
            "(KC15b/KC14c measured the transform-aware path on Rossmann RMSPE and Allstate MAE)"
        )
    # Wave 8 (fix 3, KC13b/KC14): the ensembling tiers are mutually
    # exclusive — bagging replicates the selected arm while blend/stack
    # combine the whole pool, so combining them is a semantic the artifact
    # contract cannot express. Loud before any pre-work, the same contract
    # as the other pool options.
    if sum((config.ensemble_bagging > 1, config.ensemble_blend, config.ensemble_stack)) > 1:
        raise ValueError(
            "the ensembling tiers are mutually exclusive: ensemble_bagging, ensemble_blend "
            "and ensemble_stack each define a different final-model contract (KC13b: the "
            "remaining 0.0042 is ensembling — pick one tier per run)"
        )
    # Wave 12 C (fix 2, R2 §2.4): the OOF-TE contract is enforced, not
    # advised. te_folds' pydantic bound (>= 2) already refuses the request;
    # this check carries the citation for anyone reaching the trainer with a
    # bypassed model (model_construct) and documents the contract in code.
    if config.target_encode and config.te_folds < 2:
        raise ValueError(
            "target_encode: a global (non-OOF) target encoding is REFUSED — in-loop target "
            "encoding inflated ROC-AUC by +2.42 points on average (95% CI 0.62-4.89; Sharma "
            "2026, arXiv:2611.18598) and scikit-learn's own demo measures train 0.858 vs test "
            "0.634 without cross-fitting; every train row must be encoded by a map fitted on "
            "the other folds (te_folds >= 2)"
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
    if config.target_encode and multiclass:
        # Wave 12 C (fix 2): the TE arm is the sklearn TargetEncoder regime —
        # binary/continuous targets. k>2 labels need per-class statistics
        # (CatBoost's ordered TS), which this vocabulary does not create;
        # an ordinal mean-of-class-codes encoding would be a silent lie.
        raise ValueError(
            "target_encode is a binary/regression option: a k>2 target needs per-class "
            "target statistics (the sklearn TargetEncoder regime is binary/continuous; "
            "R2 §7 build #2) — use the native/one-hot arbitration or per-class encodings "
            "built explicitly"
        )
    if multiclass:
        prior = np.bincount(y_fit, minlength=len(labels)) / len(y_fit)
        # Wave 8 (fix 3): the naive baseline's inner predictions are stashed
        # — blend/stack members are ALL fitted arms, the constant included
        # (KC14 Porto: "2 single models would have been enough").
        naive_valid_predictions = np.tile(prior, (len(y_valid), 1))
        baseline_score = scores(y_valid, naive_valid_predictions, scoring_task,
                                include_logloss=(metric == "logloss"))
    else:
        baseline = float(np.mean(y_fit))
        naive_valid_predictions = np.full(len(y_valid), baseline)
        baseline_score = scores(y_valid, naive_valid_predictions, scoring_task,
                                include_logloss=(metric == "logloss"))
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
    # Wave 8 (fixes 1 + 2): the new model-family arms, opt-in exactly like
    # the boosted candidate. Both carry config.derived on every task (they
    # are new arms — no historical byte-identity to preserve — and the
    # derive pass is paid once for the whole pool); the XGBoost arm is
    # unavailable-graceful when the optional extra is absent, the Random
    # Forest arm when scikit-learn is.
    if config.boosting_xgb:
        variants["xgboost"] = config.derived
    if config.random_forest:
        variants["random_forest"] = config.derived
    # Wave 8 (fix 4, KC15): the time-series classics — per-entity mean /
    # median, seasonal-naive, drift — join as pool candidates when the
    # operator opts in; they are statistics arms (no derived features, no
    # matrix) and report their honest unavailable reasons in the loop.
    if config.timeseries_classics:
        for ts_name in _TS_CLASSIC_CANDIDATES:
            variants[ts_name] = []
    # Wave 12 C (fix 3, R2 §7 build #3): the budgeted interaction search —
    # OpenFE-style coarse pruning inside the inner split (see
    # _search_interactions). The survivors ride every arm that can carry
    # derived features (the boosted candidates always when the search ran —
    # the Allstate winner's interactions WERE the GBM's features; the
    # xgb/rf arms and the gradient-descent "derived" arm join them), the
    # block is recorded in the report, and the artifact's derived list
    # carries the decision for replay. interaction_search=0 (the default)
    # skips all of it — byte-identical.
    interaction_block = None
    if config.interaction_search > 0:
        interaction_block, interaction_survivors = _search_interactions(
            fit, validation, y_valid, manifest, config)
        if interaction_survivors:
            variants["derived"] = [*config.derived, *interaction_survivors]
            for arm in ("lightgbm", "xgboost", "random_forest"):
                if arm in variants:
                    variants[arm] = [*variants[arm], *interaction_survivors]
    # Fix wave 3 (KC7 §2): surface the embedded screen pre-work (harness
    # payload + profiler + adversarial validation) that ran before the first
    # candidate fit. The candidate deadline has covered this wall time all
    # along (deadline = run start + budget), but the report never said so —
    # KC7 measured 718s of unbudgeted pre-work at budget_seconds=10 with the
    # starvation warning arriving only after the candidates had also starved.
    prework_seconds = time.monotonic() - started
    # Fix wave 7: the per-candidate inner-fit wall seconds (the refit budget
    # planner's cost model).
    fit_seconds: dict[str, float] = {}
    # Wave 10 (fix 2, w5-criteo): the RUN's encoder verdict — set once by
    # the inner-split arbitration (whichever boosting arm carries it), read
    # by every later boosting arm's fit and by the final refit: one
    # consistent encoder choice per run, never a per-arm matrix.
    # Wave 12 C (fix 2): the verdict is the arbitration winner VERBATIM —
    # "native" | "onehot" | "te" (the TE arm joins, R2 §7 build #2).
    run_verdict = None
    arbitration_attempted = False
    for name, features in variants.items():
        if multiclass and name in ("linear", "derived", "discovered", *_TS_CLASSIC_CANDIDATES):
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
            # Wave 8 (fix 4): the TS classics report the same honest status
            # on the k>2 path — per-entity statistics are the regression/
            # binary winners' family (KC15), not a softmax arm.
            results.append({"candidate": name, "status": "unavailable_multiclass"})
            continue
        if name == "xgboost" and not _xgboost_available():
            # Wave 8 (fix 1): the optional extra is absent — the arm reports
            # the fact and the pool continues (the unavailable_multiclass
            # precedent; KC12's fix list: the arm must never crash a run).
            results.append({"candidate": name, "status": "unavailable_xgboost (extra not installed)"})
            continue
        try:
            candidate_started = time.monotonic()
            if (name in ("lightgbm", "xgboost") and config.native_categorical
                    and config.categorical_strategy == "auto"
                    and run_verdict is None and not arbitration_attempted):
                # Fix wave 7 (KC14 Porto): the auto strategy arbitrates the
                # categorical path on the inner split — both code-column
                # paths fit, the better inner metric wins (deterministic,
                # validation-only), and the verdict rides to the final refit.
                # Wave 10 (fix 2, w5-criteo): the arbitration is the RUN's
                # encoder decision — it fires exactly once, on the FIRST
                # boosting arm in the pool (lightgbm when boosting is on;
                # the XGB arm itself when it is not), and BOTH arms ride
                # the verdict.
                arbitration_attempted = True
                arbitration, model, state, predictions, metrics = _fit_arbitrated_categorical(
                    fit, validation, y_valid, manifest, config, features, labels,
                    deadline, metric, scoring_task, candidate=name)
                if arbitration is not None:
                    run_verdict = arbitration["winner"]
            elif name in ("lightgbm", "xgboost") and run_verdict is not None:
                # Wave 10 (fix 2): the second boosting arm rides the run's
                # arbitration verdict — one consistent encoder choice per
                # run, never a per-arm matrix. Wave 12 C (fix 2): a "te"
                # verdict rides as the TE-mode matrix.
                arbitration = None
                model, state = _fit_model(fit, manifest, config, features, labels, deadline,
                                          name, native=run_verdict == "native",
                                          te=run_verdict == "te")
                predictions = _partition_predictions(validation, fit, manifest, config, features, model, state)
                metrics = scores(y_valid, predictions, scoring_task,
                                 include_logloss=(metric == "logloss"))
            else:
                arbitration = None
                model, state = _fit_model(fit, manifest, config, features, labels, deadline, name)
                predictions = _partition_predictions(validation, fit, manifest, config, features, model, state)
                metrics = scores(y_valid, predictions, scoring_task,
                                 include_logloss=(metric == "logloss"))
            fit_seconds[name] = time.monotonic() - candidate_started
        except _XGBoostNativeUnavailable as exc:
            # Wave 10 (fix 2): the native-categorical path needs pandas and
            # the extra is absent — the arm reports the named status and the
            # pool continues (the unavailable_multiclass precedent; never a
            # crash). Only the native verdict ever raises here, so the arm
            # stays out of the pool rather than silently switching matrices.
            results.append({"candidate": name, "status": f"unavailable_{exc.reason}"})
            continue
        except _TSClassicUnavailable as exc:
            # Wave 8 (fix 4, KC15): a classic arm's honest unavailable
            # reason (not chronological / no entity column / no observable
            # period) — reported, never a run failure.
            results.append({"candidate": name, "status": f"unavailable_{exc.reason}"})
            continue
        except TimeoutError:
            results.append({"candidate": name, "status": "timed_out"})
            continue
        except ModuleNotFoundError as exc:
            # linear_cv in the minimal environment: scikit-learn is optional,
            # so the candidate reports unavailable instead of failing the run;
            # the numpy-only gradient-descent candidate still competes.
            # Wave 8 (fixes 1 + 2): the new arms report their own named
            # statuses for the same contract — candidate-aware, so the
            # linear_cv candidate keeps its historical status.
            if exc.name == "xgboost":
                results.append({"candidate": name, "status": "unavailable_xgboost (extra not installed)"})
                continue
            if name == "random_forest" and exc.name in ("sklearn", "scikit-learn"):
                results.append({"candidate": name,
                                "status": "unavailable_random_forest (scikit-learn not installed)"})
                continue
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
    # Wave 8 (fix 3): a tier requested but the pool degenerated to the naive
    # constant has nothing to ensemble — disclosed, never structural (the
    # constant artifact must stay byte-comparable for replay).
    ensemble_skip_warning = None
    # Wave 11 (fix B, KC12c): the joint member-refit budget plan's disclosure
    # (None on ample-budget runs — the plan bound nothing, artifacts and
    # reports stay byte-identical to the pre-wave-11 path).
    joint_plan_warning = None
    # Wave 12 (B2, blocker #7): the archived member names riding the joint
    # plan — data for the top-of-report capacity notice (never only prose).
    joint_archived: list[str] = []
    # Wave 8 (fix 3, KC13b: "the remaining 0.0042 is ensembling"; KC14:
    # Porto 1st = 6-model blend, Allstate 1st = 81 models stacked): the
    # active ensembling tier. Members are refit on the FULL training
    # partition (the standard final-refit contract); the ensembling
    # decision (bagging seeds, blend weights, stack coefficients) is
    # fitted on the members' INNER-VALIDATION predictions only —
    # validation-only, recorded in the artifact, replayed verbatim.
    ensemble_tier = ("bagging" if config.ensemble_bagging > 1
                     else "blend" if config.ensemble_blend
                     else "stack" if config.ensemble_stack else None)
    if selected == "naive":
        y_train, _ = _target(train, manifest.target, config.task, labels)
        report_state, predicted = _naive_artifact(y_train, labels, len(test))
        # Wave 11 (fix A, KC15b/KC14c): the constant lives in the model's
        # recorded target space; the run's OUTPUT contract is the metric's
        # natural raw space (the identity when no transform is declared —
        # byte-identical defaults).
        predicted = _inverse_target_transform(predicted, config.target_transform)
        if ensemble_tier is not None:
            ensemble_skip_warning = (
                f"ensemble tier {ensemble_tier!r} skipped: the pool degenerated to the naive "
                "constant (no completed model arms to ensemble) — the tier is recorded in the "
                "config and the run shipped the constant unmodified"
            )
    else:
        derived = variants[selected]
        # Fix wave 7 (KC14 CTP/KC12): plan the LightGBM final refit against
        # the remaining budget — scaled rounds/leaves on large matrices, or
        # the inner-fit model when even the scaled refit cannot fit. The
        # plan's cell count reads the INNER state's matrix width (the
        # refit's own encoder differs only in category fills, never in the
        # plan tier); deterministic, disclosed, replayed from the artifact.
        # Wave 8 (fix 7): the plan reads the CAPACITY KNOBS' values;
        # wave 8 (fix 8): the plan is time-aware — the full-capacity
        # estimate runs BEFORE any cell-tier downscaling (the W4-B Porto
        # regression: cells over the tier with 1896s of budget unused
        # still downscaled to 40/15 and cost ~1 Gini point of depth).
        refit_mode = None
        refit_plan = None
        if selected in ("lightgbm", "xgboost"):
            # Wave 10 (fix 2, w5-criteo): BOTH boosting arms' final refits
            # ride the run's encoder verdict — the arbitration's decision
            # binds the whole run (one consistent encoder choice); without
            # an arbitration the wave-3 resolution rules apply identically
            # to both arms. Wave 12 C (fix 2): the verdict is the mode
            # string ("native" | "onehot" | "te").
            refit_mode = run_verdict
            if refit_mode is None:
                refit_mode = "native" if _resolve_native(selected, config, archives[selected][1]) else "onehot"
        if selected == "lightgbm":
            refit_plan = _plan_boost_refit(
                len(train), len(fit), fit_seconds.get(selected, 0.0),
                _matrix_width(archives[selected][1], refit_mode == "native", refit_mode == "te"),
                refit_mode == "native", deadline,
                config.boosting_rounds, config.boosting_leaves)
        try:
            if ensemble_tier is None:
                if refit_plan is not None and refit_plan["mode"] == "inner_fit_fallback":
                    # The scaled refit was estimated to exceed the remaining
                    # budget: ship the already-fitted inner model (KC14 CTP:
                    # "structurally unrunnable — prework 1197s + refit exceeds
                    # 3600s max"), disclosed below and replayed by
                    # verify_training_run from the recorded mode.
                    model, state = archives[selected][0], archives[selected][1]
                else:
                    model, state = _fit_model(train, manifest, config, derived, labels, deadline,
                                               selected, native=refit_mode == "native",
                                               te=refit_mode == "te",
                                               rounds=(refit_plan or {}).get("rounds"),
                                               leaves=(refit_plan or {}).get("leaves"))
                predicted = _partition_predictions(test, train, manifest, config, derived, model, state)
                ensemble_valid = None
            else:
                # The members: bagging replicates the selected arm with the
                # deterministic seed list; blend/stack take ALL fitted arms
                # (the naive constant included — KC14 Porto: "2 single
                # models would have been enough"), in the pool's own order.
                if ensemble_tier == "bagging":
                    member_specs = [(selected, seed)
                                    for seed in _ensemble_seeds(manifest.seed, config.ensemble_bagging)]
                else:
                    member_specs = [("naive", manifest.seed)]
                    member_specs += [(entry["candidate"], manifest.seed) for entry in results
                                     if entry.get("status") == "completed"
                                     and entry.get("candidate") != "naive"]
                # The members' inner-OOF predictions in POOL order — the
                # ensembling decision's own inputs (never the refits').
                member_valid = []
                for member_name, _ in member_specs:
                    member_valid.append(naive_valid_predictions if member_name == "naive"
                                        else archives[member_name][2])
                weights = truncated = None
                if ensemble_tier == "blend":
                    # Wave 11 (fix B, KC12c): the blend weights fit moves
                    # BEFORE the member refits — the joint budget plan
                    # prioritizes members by weight, and the weights are
                    # fitted on the members' INNER-OOF predictions (never
                    # the refits), so moving the fit changes nothing but
                    # the plan's inputs (the bounded search is deterministic;
                    # the deadline only ever truncates it, and the recorded
                    # outcome is what replays).
                    incumbent = next(index for index, (member_name, _)
                                     in enumerate(member_specs) if member_name == selected)
                    weights, truncated = _fit_blend_weights(
                        member_valid, y_valid, metric, scoring_task, incumbent, deadline)
                # Wave 11 (fix B, KC12c rung (b): "member refits serialize in
                # pool order with NO JOINT BUDGET PLAN — the linear member's
                # refit ate the headroom and the SELECTED lightgbm member fell
                # to 20/15 → 0.4642→0.5109"): plan ALL member refits jointly
                # before any runs — prioritized by the tier's weights
                # (highest first), each estimated from the shared
                # full-capacity model, the SELECTED member claiming first
                # (never downgraded to fund an archive). Members the plan
                # cannot afford at full capacity ARCHIVE with the recorded
                # reason instead of eating the headroom. With ample budget
                # every member admits and the refits run exactly as before.
                member_order, member_admissions, plan_remaining = _plan_member_refits(
                    member_specs, weights, selected, len(train), len(fit),
                    fit_seconds, deadline)
                member_plans = [member_admissions[index] for index in range(len(member_specs))]
                budget_plan_bound = any(plan["mode"] == "archived" for plan in member_plans)
                member_slots, member_test_slots = {}, {}
                for index in member_order:
                    member_name, member_seed = member_specs[index]
                    if member_name == "naive":
                        y_train_all, _ = _target(train, manifest.target, config.task, labels)
                        naive_model, naive_test = _naive_artifact(y_train_all, labels, len(test))
                        member_slots[index] = {"candidate": "naive", "mode": "naive", "seed": None,
                                               "rounds": None, "leaves": None, "native": None,
                                               "plan": None, "derived": [],
                                               "model": naive_model, "encoder": {}}
                        member_test_slots[index] = naive_test
                        continue
                    if member_plans[index]["mode"] == "archived":
                        # The plan's recorded archive — the member never
                        # attempts a refit, so it can never eat the headroom.
                        record = _archived_ensemble_member(
                            member_name, manifest, config, archives, variants,
                            run_verdict, member_plans[index])
                    else:
                        record = _ensemble_member_refit(
                            member_name, member_seed, train, fit, manifest, config, labels,
                            deadline, archives, fit_seconds, run_verdict, variants)
                    member_slots[index] = record
                    # The member's OOF prediction is its ARCHIVED inner fit's
                    # (out-of-sample by construction); the train refit is
                    # what predicts the sealed test rows.
                    member_test_slots[index] = _partition_predictions(
                        test, train, manifest, config, variants[member_name],
                        record["model"], record["encoder"])
                member_records = [member_slots[index] for index in range(len(member_specs))]
                member_test = [member_test_slots[index] for index in range(len(member_specs))]
                stacker = None
                if ensemble_tier == "bagging":
                    # N seed-replicate refits, predictions averaged.
                    predicted = np.mean(np.stack(member_test), axis=0)
                    ensemble_valid = member_valid[0]
                elif ensemble_tier == "blend":
                    predicted = np.zeros_like(np.asarray(member_test[0], dtype=float))
                    ensemble_valid = np.zeros_like(np.asarray(member_valid[0], dtype=float))
                    for weight, test_predictions, valid_predictions in zip(weights, member_test, member_valid):
                        predicted = predicted + weight * np.asarray(test_predictions, dtype=float)
                        ensemble_valid = ensemble_valid + weight * np.asarray(valid_predictions, dtype=float)
                else:
                    # Level-1 logistic (binary) / linear (regression) /
                    # softmax (multiclass) on the inner-OOF design.
                    stacker = (_fit_softmax(_stack_design(member_valid, multiclass), y_valid,
                                            len(labels), deadline)
                              if multiclass else
                              _fit(_stack_design(member_valid, False), y_valid,
                                   "logistic" if config.task == "classification" else "linear", deadline))
                    predicted = _predict(_stack_design(member_test, multiclass), stacker)
                    ensemble_valid = _predict(_stack_design(member_valid, multiclass), stacker)
                ensemble_block = {"tier": ensemble_tier, "selection_metric": metric,
                                  "members": member_records}
                if ensemble_tier == "bagging":
                    ensemble_block.update(
                        seeds=[record["seed"] for record in member_records],
                        count=len(member_records),
                        evidence=("KC13b: the remaining 0.0042 is ensembling (the winner: 7 "
                                  "cumulative XGBs + median); Porto's standard 32-bag is the "
                                  "outer practice, the replay budget caps the pool at 8"))
                elif ensemble_tier == "blend":
                    ensemble_block.update(
                        weights=[float(weight) for weight in weights], search_truncated=truncated,
                        evidence=("KC14 Porto 1st: a 6-model blend where '2 single models would "
                                  "have been enough' — convex weights over every fitted arm, "
                                  "bounded coordinate descent, validation-only"))
                else:
                    ensemble_block.update(
                        stacker=stacker,
                        evidence=("KC14 Allstate 1st: 81 L1 models stacked — a level-1 "
                                  "logistic/linear on the arms' inner-OOF predictions"))
                if any(record["mode"] == "archived" for record in member_records):
                    ensemble_block["archived_members"] = [
                        record["candidate"] for record in member_records if record["mode"] == "archived"]
                if budget_plan_bound:
                    # Wave 11 (fix B): the joint plan's disclosure — the
                    # execution order, the per-member estimates and the
                    # archived set, all recorded for replay READING (the
                    # replay itself stays decision-free: each member's mode
                    # is replayed, never re-planned).
                    plan_archived = [record["candidate"] for record in member_records
                                     if record["mode"] == "archived"]
                    joint_plan_warning = (
                        f"ensemble member refits planned jointly: the remaining budget could not "
                        f"afford every member at full capacity (per-member estimates from the shared "
                        f"full-capacity model — the inner fits' measured wall seconds scaled to the "
                        f"training partition with the {_REFIT_ESTIMATE_FACTOR:g}x safety multiple), so "
                        f"the plan refits the top-weight members at full capacity in tier-weight "
                        f"order with the SELECTED member {selected!r} claiming first, and archived "
                        f"{plan_archived} with the reason recorded per member — a member's capacity "
                        "is never downgraded to fund another member's refit (KC12c rung (b): pool-order "
                        "refits ate the headroom and the selected lightgbm member fell to 20/15, "
                        "0.4642→0.5109 logloss — 'under a binding budget the blend tier doesn't just "
                        "fail, it destroys the selected member's capacity')"
                    )
                    joint_archived = list(plan_archived)
                    ensemble_block["member_budget_plan"] = {
                        "reason": "joint_member_budget_plan",
                        "selection_rule": (
                            "tier weight, highest first (the blend weights fitted on the members' "
                            "inner-OOF predictions / bagging's uniform replicates / stack's pool "
                            "order), the SELECTED member claiming first — never downgraded to "
                            "fund an archive (KC12c)"),
                        "remaining_budget_seconds": plan_remaining,
                        "execution_order": [member_specs[index][0] for index in member_order],
                        "estimates_seconds": [float(plan.get("estimate_seconds") or 0.0)
                                              for plan in member_plans],
                        "priorities": [int(plan["priority"]) for plan in member_plans],
                        "evidence": (
                            "KC12c rung (b): member refits serialized in pool order with no joint "
                            "plan — the linear member's refit ate the headroom and the SELECTED "
                            "lightgbm member fell to 20/15 (0.4642→0.5109 logloss); under a binding "
                            "budget the plan refits the top-weight members at full capacity and "
                            "archives the rest with the recorded reason"),
                    }
                # The single-model view keeps the SELECTED member's model and
                # encoder (deploy-path compatibility); the ensemble block is
                # the deployed truth predict_with_report reads.
                selected_record = next(record for record in member_records
                                       if record["candidate"] == selected)
                model, state = selected_record["model"], selected_record["encoder"]
            decode_source = archives[selected][2] if ensemble_valid is None else ensemble_valid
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
                             else _fit_qwk_thresholds(decode_source, y_valid, len(labels)))
                decode_block = {"rule": rule, "thresholds": thresholds}
                decoded = _decode_probabilities(predicted, rule, thresholds)
            # Wave 11 (fix A, KC15b finding 2 + KC14c finding 3): the run's
            # OUTPUT space is the metric's NATURAL space. When the target
            # carries a recorded transform (log1p via the prep chain /
            # config), the sealed predictions inverse-transform to raw before
            # anything is scored or stored, and the alignment fits its
            # correction THERE — KC15b measured the model-space fit (log1p,
            # factor 0.99877) HURTING sealed RMSPE +0.0056 where KC15's
            # raw-space shrink measured −0.0116. No transform declared: the
            # identity — byte-identical to the pre-wave-11 path.
            predicted = _inverse_target_transform(predicted, config.target_transform)
            if config.metric_alignment and config.task == "regression":
                # Fix wave 7 (KC14 Allstate/KC15 Rossmann): the metric-
                # optimal scalar correction, fit on the inner-validation
                # predictions and applied to the sealed-test predictions.
                # Wave 11 (fix A): the FIT runs in the metric's natural
                # space — the inner-validation predictions and targets
                # inverse-transform when the run declares a target
                # transform, so the correction is the raw-space optimal
                # (never the model-space approximation).
                fit_source = _inverse_target_transform(decode_source, config.target_transform)
                fit_values = _inverse_target_transform(y_valid, config.target_transform)
                alignment = _fit_metric_alignment(fit_source, fit_values, metric)
                if alignment is not None:
                    if config.target_transform != "none":
                        # Record BOTH the space and the factor (KC15b):
                        # the space is the artifact-contract disclosure of
                        # where the correction was fit and applies.
                        alignment = {**alignment, "space": "raw"}
                    # The before/after evidence in the same natural space
                    # (identical numbers to the pre-wave-11 path when no
                    # transform is declared — the same inputs).
                    inner_before = scores(fit_values, fit_source, scoring_task,
                                          include_logloss=(metric == "logloss")).get(metric)
                    aligned_inner = _apply_metric_alignment(fit_source, alignment)
                    inner_after = scores(fit_values, aligned_inner, scoring_task,
                                         include_logloss=(metric == "logloss")).get(metric)
                    predicted = _apply_metric_alignment(predicted, alignment)
                    alignment_report = {"metric": metric, "inner_before": inner_before,
                                        "inner_after": inner_after, **alignment}
            if ensemble_tier is None:
                report_state = {"model": model, "encoder": state, "derived": [item.model_dump() for item in derived]}
            else:
                # Wave 8 (fix 3): the ensemble block IS the deployed model —
                # the single-model view keeps the selected member's model
                # and encoder for downstream single-model readers.
                report_state = {"model": model, "encoder": state,
                                "derived": [item.model_dump() for item in variants[selected]],
                                "ensemble": ensemble_block}
            # Wave 10 (fix 3, the W4-D Rossmann finding): the encoder-
            # generation fingerprint rides every MODEL artifact at fit time,
            # so verify can tell an encoder-generation gap from tampering.
            # The constant artifact stays unstamped: it has no encoder, and
            # its replay is a label check, not a layout check.
            report_state["encoder_fingerprint"] = _encoder_fingerprint()
            if decode_block is not None:
                report_state["decode"] = decode_block
            if alignment_report is not None:
                report_state["alignment"] = {"metric": metric, **alignment}
            if ensemble_tier is None and refit_plan is not None and (
                    refit_plan["mode"] != "full"
                    or (refit_plan["rounds"], refit_plan["leaves"])
                    != (config.boosting_rounds, config.boosting_leaves)
                    or "decision" in refit_plan):
                # The artifact carries the REPLAY data: the scaled params the
                # refit actually ran (mode "full"), or just the fallback mode
                # (the shipped model is the archived inner fit — pinned
                # candidate params, replayed from the inner-train rows). The
                # report block below carries the full plan disclosure. Wave 8
                # (fix 8): a time-based decision on an over-tier matrix is
                # recorded too — the replayed outcome, never re-decided.
                report_state["refit"] = ({"mode": "inner_fit_fallback"}
                                         if refit_plan["mode"] == "inner_fit_fallback"
                                         else {"mode": "full", "rounds": refit_plan["rounds"],
                                               "leaves": refit_plan["leaves"],
                                               "decision": refit_plan.get("decision")})
                refit_report = {"mode": refit_plan["mode"], "rounds": refit_plan["rounds"],
                                "leaves": refit_plan["leaves"],
                                "estimated_cells": refit_plan["cells"]}
                if "decision" in refit_plan:
                    refit_report["decision"] = refit_plan["decision"]
                    refit_report["full_capacity_estimate_seconds"] = refit_plan.get("full_capacity_estimate_seconds")
                if refit_plan["mode"] == "inner_fit_fallback":
                    refit_report["estimated_seconds"] = refit_plan.get("estimated_seconds")
            if ensemble_tier is not None:
                # The selected member's plan is the headline refit disclosure
                # (every member's own plan rides in the ensemble block).
                selected_plan = next((record["plan"] for record in member_records
                                      if record["candidate"] == selected), None)
                if selected_plan is not None and (selected_plan["mode"] != "full"
                                                 or "decision" in selected_plan):
                    refit_report = {"mode": selected_plan["mode"],
                                    "rounds": selected_plan["rounds"],
                                    "leaves": selected_plan["leaves"],
                                    "estimated_cells": selected_plan["cells"]}
                    if "decision" in selected_plan:
                        refit_report["decision"] = selected_plan["decision"]
                        refit_report["full_capacity_estimate_seconds"] = selected_plan.get("full_capacity_estimate_seconds")
                    if selected_plan["mode"] == "inner_fit_fallback":
                        refit_report["estimated_seconds"] = selected_plan.get("estimated_seconds")
        except TimeoutError:
            results.append({"candidate": selected, "status": "final_refit_timed_out"})
            fallback_warning = (f"the selected {selected!r} model timed out on its final refit, so the test "
                                "scores are for a constant (naive) prediction; raise budget_seconds")
            selected = "naive"
            y_train, _ = _target(train, manifest.target, config.task, labels)
            report_state, predicted = _naive_artifact(y_train, labels, len(test))
            # Wave 11 (fix A): the fallback constant honors the same
            # natural-space output contract as the degenerate pool above.
            predicted = _inverse_target_transform(predicted, config.target_transform)
        if refit_report is not None:
            # Fix wave 7 disclosure (KC14 CTP/KC12) — loud, never silent:
            # the structurally-unrunnable refit is exactly the case KC14
            # measured shipping a constant with only a warning to show.
            # Wave 8 (fix 8): the third branch — the time-headroom keep —
            # carries its own disclosure with the W4-B evidence.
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
            elif refit_report.get("decision") == "time_headroom":
                # Fix 8 (the W4-B Porto regression, wave-7-caused): cells over
                # the tier, budget with headroom — the full-capacity refit ran.
                refit_warning = (
                    f"final LightGBM refit kept full capacity ({refit_report['rounds']} rounds / "
                    f"{refit_report['leaves']} leaves): ~{refit_report['estimated_cells']:,} matrix cells "
                    f"exceed the cell tier, but the full-capacity estimate "
                    f"({refit_report['full_capacity_estimate_seconds']:.1f}s — the inner fit's measured "
                    f"wall time scaled by the train/inner row ratio with the 1.5x safety multiple) fits "
                    f"the remaining budget (W4-B Porto: ~54,759,550 cells tripped the 20M tier and the "
                    f"refit ran 40/15 with 1896s of the 3600s budget unused, costing 0.28110 vs KC14's "
                    f"0.29091 sealed Gini — the wave-7-caused regression this fixes; KC14 proved 120/31 "
                    f"completes Porto in 2379s total). The fit-time decision may vary across machines "
                    f"or timing jitter; replay determinism is preserved because the recorded decision "
                    f"is replayed, not re-decided"
                )
            else:
                tier = (_REFIT_SCALE_DEEP_CELLS if refit_report["rounds"] == 20
                        else _REFIT_SCALE_CELLS)
                refit_warning = (
                    f"budget-scaled LightGBM refit: ~{refit_report['estimated_cells']:,} matrix cells "
                    f"exceed the {tier:,} cell tier and the full-capacity estimate exceeded the "
                    f"remaining budget, so the final refit ran {refit_report['rounds']} rounds / "
                    f"{refit_report['leaves']} leaves instead of "
                    f"{config.boosting_rounds}/{config.boosting_leaves} (KC14 CTP: 200k×202 was "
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
    # Wave 11 (fix A, KC15b/KC14c): the sealed scoring runs in the metric's
    # NATURAL space — with a recorded target transform the observed targets
    # inverse-transform alongside the predictions (the identity, and
    # byte-identical reports, when none is declared).
    actual = _inverse_target_transform(actual, config.target_transform)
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
    # Wave 11 (fix A, KC15b/KC14c): the natural-space output disclosure —
    # a declared target transform changes the run's output contract, and the
    # change is named, never silent.
    transform_warning = None
    if config.target_transform != "none":
        transform_warning = (
            f"target_transform={config.target_transform!r} declared: the target column carries the "
            "prep chain's recorded log_transform(offset=1) output (KC15b's Rossmann full-stack shape — "
            "the model fits log1p(Sales)), so the run's sealed-test predictions, sealed scores and the "
            "deployed predict path operate in the metric's NATURAL raw space via expm1, and the metric "
            "alignment fits and applies its correction there (KC15b: the model-space alignment factor "
            "0.99877 measured +0.0056 sealed RMSPE harm where KC15's raw-space shrink measured −0.0116; "
            "KC14c: 'the log-trick is a fit-path transform, not a post-fit location correction'); the "
            "pool still fits and selects in the model's recorded target space, and the alignment record "
            "carries both the space and the factor"
        )
    report_warnings = [
        # Wave 12 (B2, Panel-3 blocker #7): the row-scaled default's
        # disclosure — the operator must know the budget was chosen for
        # them (the old fixed 10 was silent; KC3 measured it starving the
        # pool so the naive constant won). Absent on every explicit-budget
        # run — byte-identical warnings there.
        *(
            [
                f"budget_seconds defaulted to {config.budget_seconds:g} by the row-scaled default "
                f"ladder ({len(rows)} training rows; ladder: <=100k -> 600s, <=1M -> 1800s, "
                f"<=5M -> 3600s, <=20M -> 7200s, above -> the 14400s cap) — set budget_seconds "
                "explicitly to pin it (KC3: the old fixed default 10 starved 'linear' so the naive "
                "constant won at AUC 0.500)"
            ]
            if budget_defaulted
            else []
        ),
        *split_warn,
        *([fallback_warning] if fallback_warning else []),
        *([starvation_warning] if starvation_warning else []),
        *multiclass_warnings,
        # Wave 8 (fix 3): the skipped-tier disclosure (naive-degenerated pool).
        *([ensemble_skip_warning] if ensemble_skip_warning else []),
        # Wave 11 (fix B, KC12c): the joint member-refit budget plan's
        # disclosure — a binding plan must never pass silently.
        *([joint_plan_warning] if joint_plan_warning else []),
        # Fix wave 7 (KC14 CTP/KC12): the budget-scaled refit disclosure —
        # the structurally-unrunnable case must never pass silently.
        *([refit_warning] if refit_warning else []),
        # Wave 11 (fix A): the recorded-transform disclosure.
        *([transform_warning] if transform_warning else []),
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
                                                  decoded=(None if decoded is None else decoded[indices]),
                                                  include_logloss=(metric == "logloss"))})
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
    # Wave 12 (B2, Panel-3 blocker #7): the capacity notice is the report's
    # FIRST block — before the dataset, the scores, everything — so a
    # refit downgrade can never hide below the fold again (KC12b: the
    # −0.036 AUC tier cost was carried by a warnings-channel string only).
    # None on every full-capacity run: the key is absent, byte-identical.
    report = {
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
        "test": {"support": len(test), "scores": scores(actual, predicted, scoring_task, decoded=decoded,
                                                        include_logloss=(metric == "logloss")),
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
        # Wave 12 C (fix 3): the interaction search's disclosure (None when
        # interaction_search=0 — byte-identical reports): candidates
        # generated/evaluated, the budget, the pruning basis and the
        # survivors with their scores.
        "interaction_search": interaction_block,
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
    notice = capacity_notice(config, refit_report, fallback_warning,
                             joint_plan_warning, joint_archived)
    if notice is not None:
        report = {"capacity_notice": notice, **report}
    return report



def predict_with_report(report: dict, rows: list[dict], history: list[dict] = ()) -> list[float]:
    """Score new rows with the model recorded in a train_baseline report (no target needed).

    Classification returns positive-class probabilities, regression returns values;
    a multiclass report (fix wave 3, KC5 §3.2) returns each row's class
    probability vector, ordered like the report's ``classes`` list.
    ``history`` (the training rows) is needed when the model uses derived
    temporal features or a time-series classic arm (fix 4 — the seasonal-naive
    lookups read the strictly-past target values), and for wave 8 ensembled
    reports the member models combine exactly as the run did.
    """
    artifact = report["artifact"]
    # Wave 11 (fix C, KC12c): resolve any sidecar model references — a run
    # JSON written by write_training_run carries large serialized models in
    # side files whose sha256 the load verifies; the deployed prediction path
    # reads the same recorded model the run's sealed predictions came from.
    # Inline models pass through untouched (the resolution is idempotent).
    if isinstance(artifact.get("model"), dict):
        artifact["model"] = _resolve_model_reference(artifact["model"])
    if isinstance(artifact.get("ensemble"), dict):
        for record in artifact["ensemble"].get("members") or []:
            if isinstance(record.get("model"), dict):
                record["model"] = _resolve_model_reference(record["model"])
    if artifact.get("kind") == "constant":
        value = artifact["value"]
        if isinstance(value, list):
            return [[float(share) for share in value] for _ in rows]
        # Wave 11 (fix A, KC15b/KC14c): a declared target transform puts the
        # DEPLOYED output in the metric's natural raw space — the recorded
        # constant lives in the model's space, so it inverse-transforms like
        # every other prediction (the identity when none is declared).
        transform = TrainingConfig.model_validate(report["config"]).target_transform
        return [float(_inverse_target_transform(value, transform))] * len(rows)
    config = TrainingConfig.model_validate(report["config"])
    manifest = SplitManifest.model_validate(report["validation_manifest"])
    derived = [Feature.model_validate(feature) for feature in artifact["derived"]]
    if (derived or artifact["model"].get("kind") == "ts_classic") and not history:
        raise ValueError("this model uses derived features or time-series classic lookups; "
                        "pass the training rows as history")
    missing = set(config.features) - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"rows are missing model features: {sorted(missing)}")
    if artifact.get("ensemble") is not None:
        # Wave 8 (fix 3): the deployed ensemble — each recorded member model
        # predicts the new rows, then the tier's recorded combination applies
        # (bagging mean / blend convex weights / the recorded level-1 stacker).
        ensemble_info = artifact["ensemble"]
        members = []
        for record in ensemble_info["members"]:
            if record["candidate"] == "naive":
                value = record["model"]["value"]
                members.append(np.tile(np.asarray(value, dtype=float), (len(rows), 1))
                               if isinstance(value, list) else np.full(len(rows), float(value)))
                continue
            member_derived = [Feature.model_validate(feature) for feature in record["derived"]]
            members.append(np.asarray(_partition_predictions(
                list(rows), list(history), manifest, config, member_derived,
                record["model"], record["encoder"])))
        tier = ensemble_info["tier"]
        if tier == "bagging":
            predicted = np.mean(np.stack(members), axis=0)
        elif tier == "blend":
            predicted = np.zeros_like(members[0])
            for weight, member_predictions in zip(ensemble_info["weights"], members):
                predicted = predicted + weight * member_predictions
        else:
            # The level-1 design is wide exactly when the run was multiclass
            # (k>2 class probability columns per member).
            predicted = _predict(_stack_design(members, len(report["classes"]) > 2),
                                 ensemble_info["stacker"])
        if predicted.ndim == 2:
            return [[float(value) for value in row] for row in predicted]
        # Wave 11 (fix A): the output boundary — the recorded transform's
        # inverse maps the combination to the metric's natural space before
        # the recorded alignment applies there.
        predicted = _inverse_target_transform(predicted, config.target_transform)
        predicted = _apply_metric_alignment(predicted, artifact.get("alignment"))
        return [float(value) for value in predicted]
    predicted = np.asarray(_partition_predictions(list(rows), list(history), manifest, config, derived,
                                                   artifact["model"], artifact["encoder"]))
    if predicted.ndim == 2:
        return [[float(value) for value in row] for row in predicted]
    # Fix wave 7 (KC14 Allstate/KC15 Rossmann): the recorded metric
    # alignment is part of the deployed model's output contract — the sealed
    # test predictions were aligned, so new rows are too (the artifact
    # records the exact factor/shift; regression-only by construction).
    # Wave 11 (fix A): the output boundary — the natural-space alignment
    # applies after the recorded transform's inverse.
    predicted = _inverse_target_transform(predicted, config.target_transform)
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
    # Wave 11 (fix A, KC15b/KC14c): the replay scores in the metric's
    # NATURAL space — with a recorded target transform the observed targets
    # inverse-transform exactly as the recorded run did (the identity when
    # none is declared; the recorded config reproduces the boundary).
    actual = _inverse_target_transform(actual, config.target_transform)
    # Fix wave 3 (KC5 §3.2): the label count decides the scoring path, so a
    # multiclass report replays through the same multiclass scores.
    scoring_task = "multiclass" if len(labels) > 2 else config.task
    # Wave 8 (fix 5, KC12): the binary logloss rides the recorded scores
    # exactly when the run selected on it — the re-score must compute the
    # same key set the recorded run did.
    metric = _resolve_selection_metric(config, labels)
    artifact = report["artifact"]
    # Wave 11 (fix C, KC12c): resolve any sidecar model references — a run
    # JSON written by write_training_run carries large serialized models (the
    # RF member's 300-tree forest) in side files whose sha256 the load
    # verifies. Inline models pass through untouched; the resolution is
    # idempotent, so in-memory reports re-verify unchanged.
    if isinstance(artifact.get("model"), dict):
        artifact["model"] = _resolve_model_reference(artifact["model"])
    ensemble_info = artifact.get("ensemble")
    if isinstance(ensemble_info, dict):
        for record in ensemble_info.get("members") or []:
            if isinstance(record.get("model"), dict):
                record["model"] = _resolve_model_reference(record["model"])
    # Wave 10 (fix 3, the W4-D Rossmann finding): the encoder-generation
    # gate. Model artifacts carry the fingerprint of the code that fit
    # them; when it differs from the current generation the replay cannot be
    # trusted to re-derive the same model (wave-8's code-map encoder change
    # is the measured case — pre-wave-8 artifacts fail with a raw mismatch
    # error), so verify refuses with the actionable message instead of a
    # bare "disagrees with training partition". Cross-generation
    # verification is out of scope by design: an artifact verifies under the
    # code that fit it. Pre-wave-10 artifacts carry no stamp; their replay
    # is attempted as before, and a mismatch now explains itself.
    recorded_encoder_fingerprint = artifact.get("encoder_fingerprint")
    if (recorded_encoder_fingerprint is not None
            and recorded_encoder_fingerprint != _encoder_fingerprint()):
        raise ValueError(_stale_artifact_message(
            f"fitted under encoder fingerprint {recorded_encoder_fingerprint!r}, "
            f"current code's is {_encoder_fingerprint()!r}"))
    decoded = None
    if artifact.get("ensemble") is not None:
        # Wave 8 (fix 3): the ensembled replay. Every member is refit from its
        # recorded replay essentials (mode "full" — train-partition refit at
        # the recorded rounds/leaves/seed — or "archived" — the inner-fit
        # model, refit on the recorded inner partition exactly like the
        # wave-7 inner_fit_fallback), each compared to its recorded model,
        # then the tier's recorded combination reproduces the predictions:
        # bagging = member mean, blend = recorded convex weights, stack =
        # the recorded level-1 model over the members' design. Decision-free
        # replay — the weights/coefficients/seeds are replayed, never refit.
        ensemble_info = artifact["ensemble"]
        members = []
        for record in ensemble_info["members"]:
            member_name = record["candidate"]
            if member_name == "naive":
                y_training, _ = _target(training, manifest.target, config.task, labels)
                replayed_model, member_predicted = _naive_artifact(y_training, labels, len(test))
                if record["model"] != replayed_model:
                    raise ValueError("ensemble member 'naive' disagrees with training labels")
                members.append(member_predicted)
                continue
            member_derived = [Feature.model_validate(feature) for feature in record["derived"]]
            # Wave 12 C (fix 2): the TE-mode stamp rides the member replay
            # exactly like the native stamp (the te matrix rebuilds from it).
            member_te = bool(record["model"].get("te_encoded"))
            if record["mode"] == "archived":
                # Wave 10 (fix 2): the XGB member's stamp carries
                # the same contract lightgbm's always has.
                member_native = (bool(record["model"].get("categorical")) and not member_te
                                 if member_name in ("lightgbm", "xgboost") else None)
                expected, fitted = _fit_model(
                    [training[index] for index in inner.train_indices],
                    manifest, config, member_derived, labels, math.inf, member_name,
                    native=member_native, te=member_te)
            else:
                expected, fitted = _fit_model(
                    training, manifest, config, member_derived, labels, math.inf, member_name,
                    native=(record.get("native") if member_name in ("lightgbm", "xgboost") else None),
                    te=member_te,
                    rounds=record.get("rounds"), leaves=record.get("leaves"),
                    seed=record.get("seed"))
            if record["model"] != expected or record["encoder"] != fitted:
                if recorded_encoder_fingerprint is None:
                    # Pre-wave-10 artifact: no stamp, so an encoder-
                    # generation gap cannot be told from tampering — say
                    # what the mismatch most likely means and what to do
                    # (the W4-D Rossmann case's message).
                    raise ValueError(_stale_artifact_message(
                        "an ensemble member's model or encoder disagrees with the "
                        "training partition and the artifact carries no encoder "
                        "fingerprint, so an encoder-generation change cannot be "
                        "told from tampering"))
                raise ValueError("ensemble member model or encoder disagrees with training partition")
            members.append(_partition_predictions(test, training, manifest, config, member_derived,
                                                   expected, fitted))
        tier = ensemble_info["tier"]
        if tier == "bagging":
            predicted = np.mean(np.stack(members), axis=0)
        elif tier == "blend":
            predicted = np.zeros_like(np.asarray(members[0], dtype=float))
            for weight, member_predictions in zip(ensemble_info["weights"], members):
                predicted = predicted + weight * np.asarray(member_predictions, dtype=float)
        else:
            predicted = _predict(_stack_design(members, len(labels) > 2), ensemble_info["stacker"])
        # Wave 11 (fix A): the output boundary — the recorded transform's
        # inverse maps the replayed combination to the metric's natural
        # space before the recorded alignment applies there.
        predicted = _inverse_target_transform(predicted, config.target_transform)
        predicted = _apply_metric_alignment(predicted, artifact.get("alignment"))
        decode_info = artifact.get("decode")
        if decode_info is not None:
            decoded = _decode_probabilities(predicted, decode_info["rule"], decode_info["thresholds"])
    elif artifact.get("kind") == "constant":
        expected, _ = _target(training, manifest.target, config.task, labels)
        replayed_state, predicted = _naive_artifact(expected, labels, len(test))
        if artifact != replayed_state:
            raise ValueError("baseline disagrees with training labels")
        # Wave 11 (fix A): the degenerate-pool constant honors the same
        # natural-space output boundary the recorded run scored under.
        predicted = _inverse_target_transform(predicted, config.target_transform)
    else:
        derived = [Feature.model_validate(feature) for feature in artifact["derived"]]
        selected = report["selected"]
        if selected == "lightgbm" and not config.boosting:
            raise ValueError("training configuration did not enable LightGBM")
        # Wave 8 (fixes 1/2/4): the new arms replay only when their pool
        # flag was on — the same tamper guard the boosted candidate has.
        if selected == "xgboost" and not config.boosting_xgb:
            raise ValueError("training configuration did not enable XGBoost")
        if selected == "random_forest" and not config.random_forest:
            raise ValueError("training configuration did not enable Random Forest")
        if selected in _TS_CLASSIC_CANDIDATES and not config.timeseries_classics:
            raise ValueError("training configuration did not enable the time-series classics")
        # Fix wave 7 (KC14 Porto): replay the categorical verdict from the
        # model's own native stamp — the booster text binds it (a flipped
        # stamp rebuilds a different matrix and cannot reproduce the
        # recorded model), and pre-wave-7 reports replay through the same
        # rule they were fitted under. Wave 10 (fix 2, w5-criteo): the XGB
        # arm's stamp carries the same contract — its matrix and
        # category-dtype frame rebuild from it. Wave 12 C (fix 2): the
        # te_encoded stamp replays the OOF-TE matrix the same way.
        te_stamp = bool(artifact["model"].get("te_encoded"))
        native = (bool(artifact["model"].get("categorical")) and not te_stamp
                  if selected in ("lightgbm", "xgboost") else None)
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
                                          math.inf, selected, native=native, te=te_stamp)
        else:
            expected, fitted = _fit_model(training, manifest, config, derived, labels, math.inf,
                                          selected, native=native, te=te_stamp,
                                          rounds=refit_info.get("rounds"),
                                          leaves=refit_info.get("leaves"))
        if artifact["encoder"] != fitted or artifact["model"] != expected:
            if recorded_encoder_fingerprint is None:
                # Pre-wave-10 artifact (the W4-D Rossmann case): no stamp,
                # so an encoder-generation gap cannot be told from
                # tampering — the raw mismatch error becomes the
                # actionable message.
                raise ValueError(_stale_artifact_message(
                    "the replayed model or encoder disagrees with the training "
                    "partition and the artifact carries no encoder fingerprint, "
                    "so an encoder-generation change cannot be told from tampering"))
            raise ValueError("fitted model or encoder disagrees with training partition")
        predicted = _partition_predictions(test, training, manifest, config, derived, expected, fitted)
        # Fix wave 7 (KC14/KC15): replay the recorded metric alignment
        # exactly — the recorded factor/shift applied to the replayed
        # predictions must reproduce the recorded aligned scores.
        # Wave 11 (fix A): the output boundary — the recorded transform's
        # inverse maps the replayed predictions to the metric's natural
        # space before the recorded alignment applies there.
        predicted = _inverse_target_transform(predicted, config.target_transform)
        predicted = _apply_metric_alignment(predicted, artifact.get("alignment"))
        # Fix wave 7 (KC13/KC14): replay the recorded decode exactly — the
        # recorded thresholds applied to the replayed probabilities must
        # reproduce the recorded QWK/accuracy.
        decode_info = artifact.get("decode")
        if decode_info is not None:
            decoded = _decode_probabilities(predicted, decode_info["rule"], decode_info["thresholds"])
    prediction_hash = content_hash(_prediction_payload(predicted), ["prediction"])
    current_scores = scores(actual, predicted, scoring_task, decoded=decoded,
                            include_logloss=(metric == "logloss"))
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


# --- Wave 11 (fix C, KC12c: "RF member artifacts are ~130x bigger — a 4.76GB
# run JSON vs 20-38MB; the session died mid-download of it") — the
# artifact-slim contract ---------------------------------------------------
#
# Large serialized models (the RF arm's base64 300-tree forest is the
# measured case) leave the run JSON for a SIDE file next to it (the lake's
# sidecar convention), with the run JSON carrying the manifest reference
# (path + sha256 + size). verify/predict load from the side file when
# present and CHECK the sha256 — the sidecar is part of the artifact
# contract, so byte-identical replay is preserved (the loaded model is the
# recorded model, exactly as if it had been inline). Small models keep
# inlining, byte-identical to today.

#: A serialized artifact model above this size moves to a side file. 50MB:
#: every historical artifact class (LightGBM booster text, ridge weights,
#: ts-classic tables) stays orders under it — KC12c's normal run JSONs
#: measured 20-38MB TOTAL, so the threshold can never fire on them — while
#: the RF member case (a 4.76GB run JSON, ~130x) always fires.
_MODEL_SIDECAR_THRESHOLD_BYTES = 50 * 1024 * 1024
#: The run-JSON slot marker for a model that moved to its side file.
_SIDECAR_REFERENCE_KIND = "model_sidecar"


def _model_serialized_bytes(model):
    """The model's exact serialized footprint inside the run JSON."""
    return len(json.dumps(model, ensure_ascii=True, indent=2, allow_nan=False).encode("utf-8"))


def _resolve_model_reference(model):
    """Load a sidecar-referenced model (wave 11 fix C), verifying the
    manifest reference: the side file's bytes must match the recorded size
    AND sha256 — the sidecar is part of the artifact contract, so a changed
    or truncated side file is the same tampering a changed inline model
    always was. Inline models pass through unchanged."""
    if not (isinstance(model, dict) and model.get("kind") == _SIDECAR_REFERENCE_KIND):
        return model
    data = Path(model["path"]).read_bytes()
    if len(data) != model["size"]:
        raise ValueError(
            f"model sidecar {model['path']!r} has {len(data)} bytes but the artifact records "
            f"{model['size']} — the side file changed since the run was written"
        )
    digest = hashlib.sha256(data).hexdigest()
    if digest != model["sha256"]:
        raise ValueError(
            f"model sidecar {model['path']!r} sha256 {digest} does not match the artifact's "
            f"recorded {model['sha256']} — the side file changed since the run was written"
        )
    return json.loads(data)


def _slim_report_models(report, base_path, threshold):
    """(slim_payload, sidecar_manifest) — the artifact-slim pass (fix C).

    Every model the artifact carries — the single-model view and each
    ensemble member's record — whose serialized size exceeds ``threshold``
    moves to a SIDE file next to the run JSON; the slot becomes the manifest
    reference (path + sha256 + size). The SAME model in two slots (an
    ensemble's selected-member view and its member record) shares ONE side
    file. The input report is never mutated; models under the threshold stay
    inline, so the slim payload serializes byte-identically to today's.
    """
    slim = copy.deepcopy(report)
    original_artifact = report.get("artifact") or {}
    slim_artifact = slim.get("artifact") or {}
    references: dict[int, dict | None] = {}
    manifest: list[dict] = []

    def reference_for(model):
        key = id(model)
        if key not in references:
            if _model_serialized_bytes(model) > threshold:
                side_path = base_path.with_name(
                    f"{base_path.name}.sidecar{len(references):02d}.json")
                payload = json.dumps(model, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
                data = payload.encode("utf-8")
                side_path.write_bytes(data)
                reference = {"kind": _SIDECAR_REFERENCE_KIND, "path": str(side_path),
                             "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
                references[key] = reference
                manifest.append(reference)
            else:
                references[key] = None
        return references[key]

    slots = []
    if isinstance(original_artifact.get("model"), dict):
        slots.append((original_artifact, slim_artifact, "model"))
    original_ensemble = original_artifact.get("ensemble") or {}
    slim_ensemble = slim_artifact.get("ensemble") or {}
    for original_record, slim_record in zip(original_ensemble.get("members") or [],
                                            slim_ensemble.get("members") or []):
        if isinstance(original_record.get("model"), dict):
            slots.append((original_record, slim_record, "model"))
    for original_container, slim_container, key in slots:
        reference = reference_for(original_container[key])
        if reference is not None:
            slim_container[key] = reference
    return slim, manifest


def write_training_run(report, path, *, sidecar_threshold_bytes=_MODEL_SIDECAR_THRESHOLD_BYTES):
    """Write a train_baseline report as the run JSON (wave 11 fix C).

    Byte-identical to the CLI's historical writer when no serialized model
    exceeds ``sidecar_threshold_bytes`` (``json.dumps(..., ensure_ascii=True,
    indent=2, allow_nan=False)`` plus a trailing newline, exclusive-create).
    Oversized models (KC12c: the RF member's 300-tree forest made a 4.76GB
    run JSON vs 20-38MB normal) move to side files next to the run JSON,
    each slot carrying the manifest reference (path + sha256 + size) that
    ``load_training_run`` / ``verify_training_run`` / ``predict_with_report``
    resolve and verify. Returns the slim payload that was written.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"run JSON {path} already exists (the writer is exclusive-create)")
    slim, _manifest = _slim_report_models(report, path, sidecar_threshold_bytes)
    serialized = json.dumps(slim, ensure_ascii=True, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as output:
        output.write(serialized + "\n")
    return slim


def load_training_run(path):
    """Load a run JSON written by :func:`write_training_run`, resolving
    model sidecars (sha256-verified) back into the in-memory report — the
    round trip ``train_baseline -> write_training_run -> load_training_run``
    reproduces the in-memory report exactly."""
    report = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    artifact = report.get("artifact")
    if isinstance(artifact, dict):
        if isinstance(artifact.get("model"), dict):
            artifact["model"] = _resolve_model_reference(artifact["model"])
        ensemble = artifact.get("ensemble")
        if isinstance(ensemble, dict):
            for record in ensemble.get("members") or []:
                if isinstance(record.get("model"), dict):
                    record["model"] = _resolve_model_reference(record["model"])
    return report
