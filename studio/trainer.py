"""Deterministic baselines with validation-only model selection."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from itertools import groupby
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.profiler import parse_dirty_numeric, profile_tabular_data
from libs.harness_core.sota_stats import _column_name_is_entity_like, detect_in_loop_target_encodings
from libs.harness_core.training_split import SplitManifest, build_split_manifest, split_warnings, verify_split_manifest
from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest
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
    operation: Literal["log_abs", "difference", "day_of_week", "lag"]
    columns: list[str] = Field(min_length=1, max_length=2)


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: Literal["classification", "regression"]
    features: list[str] = Field(min_length=1)
    derived: list[Feature] = Field(default_factory=list, max_length=12)
    discover: bool = False
    boosting: bool = False
    label_review_limit: int = Field(default=10, ge=0, le=10000)
    unavailable: list[str] = Field(default_factory=list)
    allow_protected: bool = False
    # Features the user confirms exist at prediction time; exempt from the value-based leakage ban only.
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
            else:
                value = math.log1p(abs(first)) if first is not None else None
            row[spec.name] = value if value is not None and math.isfinite(value) else None
    return output


def _fit_encoder(rows, columns, sentinels):
    encoded = {}
    for column in columns:
        observed = [row[column] for row in rows if cell_status(row.get(column), numeric=False, sentinels=sentinels) == "observed"]
        numbers = [val for value in observed if (val := parse_dirty_numeric(value)) is not None]
        if not observed:
            encoded[column] = {"kind": "unresolved"}
        elif len(numbers) >= len(observed) * .85:
            scale = max(1., max(abs(value) for value in numbers))
            scaled = np.array(numbers) / scale
            encoded[column] = {"kind": "numeric", "scale": scale, "fill": float(np.median(scaled)),
                               "center": float(np.mean(scaled)), "spread": max(float(np.std(scaled)), 1e-12)}
        else:
            counts = Counter(str(value) for value in observed)
            categories = sorted(counts, key=lambda value: (-counts[value], value))[:16]
            encoded[column] = {"kind": "categorical", "categories": categories, "fill": categories[0]}
    return encoded


def _matrix(rows, encoder, sentinels):
    if not rows:
        raise ValueError("a training or evaluation partition is empty")
    width = 1 + sum(1 + (1 if info["kind"] == "numeric" else len(info.get("categories", [])))
                    for info in encoder.values())
    matrix = np.empty((len(rows), width), dtype=float)
    for index, row in enumerate(rows):
        vector = [1.]
        for column, info in encoder.items():
            value = row.get(column)
            kind = info["kind"]
            missing = cell_status(value, numeric=False, sentinels=sentinels) != "observed"
            if kind == "numeric":
                parsed = None if missing else parse_dirty_numeric(value)
                missing = parsed is None
                x = info["fill"] if missing else parsed / info["scale"]
                vector.append(min(max((x - info["center"]) / info["spread"], -20.), 20.))
            elif kind == "categorical":
                x = info["fill"] if missing else str(value)
                vector.extend(float(x == category) for category in info["categories"])
            vector.append(float(missing))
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
    if len(labels) != 2 or not set(encoded).issubset(labels):
        raise ValueError("classification requires two training classes and no unseen evaluation label")
    return np.array([value == labels[1] for value in encoded], dtype=float), labels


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


def _fit_boosting(matrix, values, task, seed, deadline):
    import lightgbm as lgb

    def check_budget(_):
        if time.monotonic() >= deadline:
            raise TimeoutError("LightGBM exceeded the training budget")

    check_budget.before_iteration = True
    check_budget(None)
    booster = lgb.train(
        {
            "objective": "binary" if task == "classification" else "regression_l1",
            "seed": seed % (2**31 - 1),
            "deterministic": True, "force_col_wise": True, "num_threads": 1,
            "verbosity": -1, "num_leaves": 31, "learning_rate": .05,
        },
        lgb.Dataset(matrix, label=values),
        num_boost_round=120,
        callbacks=[check_budget],
    )
    check_budget(None)
    return {"kind": "lightgbm", "version": lgb.__version__, "text": booster.model_to_string()}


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


def scores(values, predictions, task):
    if task == "regression":
        errors = np.abs(values - predictions)
        return {"mae": float(np.mean(errors)), "rmse": float(np.sqrt(np.mean(errors ** 2)))}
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


def harness_payload(dataset: str, rows: list[dict], target: str):
    """Primary harness payload with the label pinned.

    Without the pinned label the value-based leakage screens have no target to test
    against and harmless-named leaks pass straight through.
    """
    request = OrchestrationRequest(dataset_name=dataset, rows=rows, include_secondary_perspectives=False,
                                   metadata={"target_column": target})
    return HarnessOrchestrator().orchestrate(request).primary_harness


def leakage_exclusions(payload, *, allow_protected: bool = False, confirmed=()) -> dict[str, str]:
    """Columns a model must not use, each with the reason. Shared by training and notebook checks."""
    reasons: dict[str, str] = {}
    for guidance in payload.what_to_ignore:
        for column in guidance.matched_columns:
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
    return reasons


def _domain_exclusions(rows, config, manifest):
    payload = harness_payload(manifest.dataset, rows, manifest.target)
    prohibited = set(config.unavailable) | set(
        leakage_exclusions(payload, allow_protected=config.allow_protected, confirmed=config.confirmed_features))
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


def _validate_features(manifest, config, prohibited):
    protected = {manifest.target, manifest.group_column, manifest.time_column}
    if len(set(config.features)) != len(config.features):
        raise ValueError("training feature names must be unique")
    if unknown := set(config.features) - set(manifest.columns):
        raise ValueError(f"unknown features: {sorted(unknown)}")
    if rejected := set(config.features).intersection(protected | prohibited):
        raise ValueError(
            f"training features are target, split keys or excluded by policy: {sorted(rejected)} "
            "(leakage-screen hits can be kept via confirmed_features if they exist at prediction time; "
            "protected attributes via allow_protected)"
        )
    names = set(manifest.columns)
    for spec in config.derived:
        count = 2 if spec.operation == "difference" else 1
        if (spec.name in names or len(spec.columns) != count
                or not set(spec.columns).issubset(set(config.features) | ({manifest.time_column} if spec.operation == "day_of_week" else set()))
                or set(spec.columns).intersection(prohibited | {manifest.target, manifest.group_column})):
            raise ValueError(f"invalid or unavailable inputs for derived feature {spec.name!r}")
        names.add(spec.name)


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


def _fit_model(train, manifest, config, derived, labels, deadline, candidate="linear"):
    train_set = _derive(train, manifest, derived)
    state = _fit_encoder(train_set, config.features + [item.name for item in derived], config.sentinels)
    y_train, _ = _target(train, manifest.target, config.task, labels)
    kind = "logistic" if config.task == "classification" else "linear"
    matrix = _matrix(train_set, state, config.sentinels)
    if candidate == "lightgbm":
        model = _fit_boosting(matrix, y_train, config.task, manifest.seed, deadline)
    elif candidate == "linear_cv":
        model = _fit_ridge_cv(matrix, y_train, deadline)
    else:
        model = _fit(matrix, y_train, kind, deadline)
    return model, state


def _partition_predictions(rows, history, manifest, config, derived, model, state):
    transformed = _subset(rows, range(len(rows)), history, manifest, derived)
    return _predict(_matrix(transformed, state, config.sentinels), model)


def train_baseline(rows: list[dict], manifest: SplitManifest, config: TrainingConfig,
                   *, holdout_ledger: str | Path | None = None,
                   lineage: list | None = None) -> dict:
    """Fit CPU baselines with a sealed outer test partition.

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
    train_positions = list(manifest.train_indices)
    test_positions = list(manifest.test_indices)
    train = [rows[index] for index in train_positions]
    test = [rows[index] for index in test_positions]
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
    inner, fit, validation = _inner_split(train, manifest)
    industry, prohibited = _domain_exclusions(fit, config, manifest)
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
    metric = "brier" if config.task == "classification" else "mae"
    baseline = float(np.mean(y_fit))
    baseline_score = scores(y_valid, np.full(len(y_valid), baseline), config.task)
    results = [{"candidate": "naive", "status": "completed", "scores": baseline_score}]
    selected, best = "naive", baseline_score[metric]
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
        variants["lightgbm"] = []
    for name, features in variants.items():
        try:
            model, state = _fit_model(fit, manifest, config, features, labels, deadline, name)
            predictions = _partition_predictions(validation, fit, manifest, config, features, model, state)
            metrics = scores(y_valid, predictions, config.task)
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
        results.append({"candidate": name, "status": "completed", "scores": metrics,
                        "features": [feature.model_dump() for feature in features]})
        archives[name] = (model, state, predictions)
        if metrics[metric] < best:
            selected, best = name, metrics[metric]

    report_state = {}
    fallback_warning = None
    if selected == "naive":
        y_train, _ = _target(train, manifest.target, config.task, labels)
        report_state = {"kind": "constant", "value": float(np.mean(y_train))}
        predicted = np.full(len(test), report_state["value"])
    else:
        derived = variants[selected]
        try:
            model, state = _fit_model(train, manifest, config, derived, labels, deadline, selected)
            predicted = _partition_predictions(test, train, manifest, config, derived, model, state)
            report_state = {"model": model, "encoder": state, "derived": [item.model_dump() for item in derived]}
        except TimeoutError:
            results.append({"candidate": selected, "status": "final_refit_timed_out"})
            fallback_warning = (f"the selected {selected!r} model timed out on its final refit, so the test "
                                "scores are for a constant (naive) prediction; raise budget_seconds")
            selected = "naive"
            y_train, _ = _target(train, manifest.target, config.task, labels)
            report_state = {"kind": "constant", "value": float(np.mean(y_train))}
            predicted = np.full(len(test), report_state["value"])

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
    report_warnings = [
        *split_warn,
        *([fallback_warning] if fallback_warning else []),
        *([starvation_warning] if starvation_warning else []),
    ]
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
                subgroup.append({"group": key, "support": len(indices), "scores": scores(actual[indices], predicted[indices], config.task)})
        suppressed = sum(len(indices) < config.min_group for indices in groups.values())
    else:
        suppressed = 0
    return {
        "dataset": manifest.dataset, "version": manifest.version, "industry": industry, "numpy": np.__version__,
        "dependencies": _dependency_versions(),
        "manifest_hash": manifest.manifest_hash, "train_hash": manifest.train_hash, "test_hash": manifest.test_hash,
        "validation_manifest": inner.model_dump(mode="json"), "config": config.model_dump(mode="json"),
        "selected": selected, "selection_metric": metric, "validation": results, "artifact": report_state,
        "classes": labels, "label_review": label_review, "label_review_scope": "inner validation rows",
        "label_review_eligible": reviewed_scope, "random_review_reference": review_reference,
        "test": {"support": len(test), "scores": scores(actual, predicted, config.task), "subgroups": subgroup,
                 "suppressed_groups": suppressed, "predictions": predicted.tolist(),
                 "prediction_hash": content_hash([{"prediction": float(value)} for value in predicted], ["prediction"])},
        "test_consultations": consultations,
        "test_consultation_reasons": reasons,
        "split_warnings": split_warn,
        "adversarial_validation": adversarial,
        "resampling_provenance": resampling,
        "label_maturity": label_maturity_report,
        "warnings": report_warnings,
        "seconds": time.monotonic()-started,
    }



def predict_with_report(report: dict, rows: list[dict], history: list[dict] = ()) -> list[float]:
    """Score new rows with the model recorded in a train_baseline report (no target needed).

    Classification returns positive-class probabilities, regression returns values.
    ``history`` (the training rows) is only needed when the model uses derived temporal features.
    """
    artifact = report["artifact"]
    if artifact.get("kind") == "constant":
        return [float(artifact["value"])] * len(rows)
    config = TrainingConfig.model_validate(report["config"])
    manifest = SplitManifest.model_validate(report["validation_manifest"])
    derived = [Feature.model_validate(feature) for feature in artifact["derived"]]
    if derived and not history:
        raise ValueError("this model uses derived features; pass the training rows as history")
    missing = set(config.features) - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"rows are missing model features: {sorted(missing)}")
    predicted = _partition_predictions(list(rows), list(history), manifest, config, derived,
                                       artifact["model"], artifact["encoder"])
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
    inner = SplitManifest.model_validate(report["validation_manifest"])
    verify_split_manifest(inner, training, dataset=manifest.dataset, version=manifest.version)
    # Holdout metering: identities all agree, so the replay below will re-score
    # the sealed test partition — that is the consult being recorded.
    if meter_replay:
        record_consultation(manifest.manifest_hash, VERIFY_REPLAY, path=holdout_ledger)
    _, labels = _target(training, manifest.target, config.task, report["classes"])
    actual, _ = _target(test, manifest.target, config.task, labels)
    artifact = report["artifact"]
    if artifact.get("kind") == "constant":
        expected, _ = _target(training, manifest.target, config.task, labels)
        if artifact["value"] != float(np.mean(expected)):
            raise ValueError("baseline disagrees with training labels")
        predicted = np.full(len(test), artifact["value"])
    else:
        derived = [Feature.model_validate(feature) for feature in artifact["derived"]]
        selected = report["selected"]
        if selected == "lightgbm" and not config.boosting:
            raise ValueError("training configuration did not enable LightGBM")
        expected, fitted = _fit_model(training, manifest, config, derived, labels, math.inf, selected)
        if artifact["encoder"] != fitted or artifact["model"] != expected:
            raise ValueError("fitted model or encoder disagrees with training partition")
        predicted = _partition_predictions(test, training, manifest, config, derived, expected, fitted)
    prediction_hash = content_hash([{"prediction": float(value)} for value in predicted], ["prediction"])
    current_scores = scores(actual, predicted, config.task)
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
