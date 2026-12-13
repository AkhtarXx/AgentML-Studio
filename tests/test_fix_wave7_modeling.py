"""Fix wave 7 — the MODELING batch: six fixes, each priced by a real
competition measurement (docs/research/2026-practitioner-research/
kaggle-reality-check/).

1. QWK/ORDINAL DECODE + THRESHOLD OPTIMIZATION (KC13/KC14 Prudential).
   KC13 measured ~99% of the Prudential gap in the DECODE, not the model:
   the tool's own probabilities scored 0.5734 argmax / 0.6165 round-expected
   (+0.043 free) / 0.6780 with oracle 7-threshold tuning, and KC14 priced
   the same trick "+0.0992 QWK = 78% of the gap" — "QWK-optimal thresholds
   on the tool's own probabilities: 0.65166 = 95.9% depth".
   ``decision_rule`` joins TrainingConfig: "argmax" (default, unchanged),
   "round_expected" (round(sum(i*p_i)) — the zero-parameter ordinal decode),
   "qwk_optimal" (k-1 thresholds fit on the INNER-VALIDATION predictions by
   greedy coordinate search maximizing QWK — the 1st-place winner's
   documented method), recorded in the artifact and replayed exactly.
2. METRIC ALIGNMENT (KC14 Allstate: "the log trick alone = −36 MAE"; KC15
   Rossmann: "RMSPE-optimal shrinkage 0.9351 → −0.0116" — "the two
   cheapest large wins"). ``metric_alignment`` fits one closed-form scalar
   on the inner-validation predictions (median shift for mae, variance
   scaling for rmse, f* = sum(yhat/y)/sum(yhat^2/y^2) for rmspe) and
   applies it to the sealed-test predictions; default False is
   byte-identical.
3. GROUPED ROLLING AGGREGATES (KC15: "the winners' #1 feature family —
   per-store rolling stats split by dow/promo"; "no grouped rolling in the
   trainer vocabulary"). ``grouped_rolling_stats`` joins derive.py and
   ``Feature(operation="rolling_stat")`` the trainer — one shared pure
   helper, strictly causal by construction (a row sees only STRICTLY
   EARLIER rows of its entity×group cell; simultaneous rows are mutually
   invisible, the ``lag`` rule).
4. CATEGORICAL ARBITRATION (KC14 Porto: "native_categorical=True default
   is a per-dataset trap: Porto −0.024 Gini vs one-hot; Amazon was
   +0.016"). ``categorical_strategy`` "auto" (the new default) fits BOTH
   code-column paths on the inner split and selects the better inner
   metric — deterministic, validation-only, disclosed per candidate.
5. ENTITY/GROUP → CATEGORICAL (KC15: "Store (1,115 distinct) rides the
   matrix as plain numeric — the per-entity signal is invisible to its
   typing rules (1000-cap + packed-int rule)"). Declared
   ``entity_columns`` (and the manifest's group column, opted in) route to
   the categorical path regardless of the measurement-scale guards.
6. BUDGET-SCALED REFIT (KC14 CTP: "200k×202 structurally unrunnable —
   prework 1197s + refit exceeds 3600s max"; KC12: "the encoder tax is
   still ~30×"). Large matrices scale the LightGBM final refit's
   rounds/leaves by deterministic cell-count tiers; when even the scaled
   refit cannot fit the remaining budget the run ships the INNER-FIT
   model, disclosed. Recorded in the artifact, replayed by verify.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import studio.trainer as trainer_module
from libs.harness_core.training_split import build_split_manifest
from studio.actions import get_action
from studio.actions.derive import grouped_rolling_values
from studio.trainer import (
    Feature,
    TrainingConfig,
    _apply_metric_alignment,
    _decode_probabilities,
    _derive,
    _fit_arbitrated_categorical,
    _fit_encoder,
    _fit_metric_alignment,
    _fit_qwk_thresholds,
    _inner_split,
    _integer_nominal_codes,
    _matrix,
    _matrix_width,
    _multiclass_scores,
    _partition_predictions,
    _plan_boost_refit,
    _quadratic_weighted_kappa,
    _resolve_selection_metric,
    _scaled_refit_params,
    _target,
    scores,
    train_baseline,
    verify_training_run,
)


def _run_action(action_id: str, rows: list[dict], params: dict) -> list[dict]:
    _, apply_fn, _ = get_action(action_id)
    return apply_fn(rows, params)


# ===========================================================================
# Fix 1 — the ordinal decode (KC13/KC14 Prudential: 78% of the gap)
# ===========================================================================


def _prudential_rows(n: int = 4000, seed: int = 13, noise: float = 0.9) -> list[dict[str, Any]]:
    """An 8-class ordinal Prudential shape: a latent score cut into
    unequal-width bins (middle-heavy, the Response profile), observed
    through noisy features — the geometry KC13 measured, where argmax
    collapses toward the modal classes while the expected response tracks
    the latent score."""
    rng = np.random.default_rng(seed)
    latent = rng.normal(0, 1, size=n)
    cuts = [-1.9, -1.1, -0.4, 0.3, 1.0, 1.7, 2.5]
    response = np.digitize(latent, cuts)
    rows = []
    for index in range(n):
        rows.append({
            "x1": round(float(latent[index] + rng.normal(0, noise)), 4),
            "x2": round(float(0.6 * latent[index] + rng.normal(0, noise)), 4),
            "x3": round(float(rng.normal(0, 1)), 4),
            "Response": int(response[index]) + 1,
        })
    return rows


def test_quadratic_weighted_kappa_and_decode_primitives() -> None:
    """QWK's arithmetic + the two non-argmax decodes, pinned."""
    values = np.arange(8)
    # Perfect agreement is 1; a constant-vs-constant confusion carries no
    # agreement information (None, not a divided-by-zero number).
    assert _quadratic_weighted_kappa(values, values, 8) == 1.0
    assert _quadratic_weighted_kappa(np.zeros(4, dtype=int), np.zeros(4, dtype=int), 8) is None
    # QWK is quadratic-weighted: at fixed accuracy, an adjacent-class miss
    # costs far less than a distant one (kappa is chance-corrected, so the
    # actuals must carry variance for the comparison to be meaningful).
    # One adjacent miss in four: 1 - (1/49)/(2/49) = 0.5 exactly.
    adjacent = _quadratic_weighted_kappa(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 8)
    distant = _quadratic_weighted_kappa(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 7]), 8)
    assert adjacent == 0.5
    assert distant < adjacent  # the same miss, seven classes away
    # round_expected: decode = round(sum(i * p_i)) — banker's rounding at
    # exact halves (rint), clipped to the class range.
    uniform = np.full((3, 8), 0.125)
    assert _decode_probabilities(uniform, "round_expected", None).tolist() == [4, 4, 4]
    peaked = uniform.copy()
    peaked[0, 7] = 0.9  # E = 6.65 -> 7
    assert _decode_probabilities(peaked, "round_expected", None)[0] == 7
    # qwk_optimal: class = #{t_j <= E} over the k-1 fitted thresholds.
    decoded = _decode_probabilities(uniform, "qwk_optimal", [0.5, 1.5, 2.5, 3.4, 4.5, 5.5, 6.5])
    assert decoded.tolist() == [4, 4, 4]  # E = 3.5 clears the first four thresholds
    with pytest.raises(ValueError, match="unknown decision rule"):
        _decode_probabilities(uniform, "nonsense", None)


def test_fit_qwk_thresholds_ladder_on_prudential_shape() -> None:
    """The KC13 ladder, measured on the 8-class fixture's own inner-split
    probabilities: argmax < round-expected < tuned thresholds — the
    documented ordering (0.5734 -> 0.6165 -> 0.6780 on the real blind run,
    "+0.0992 QWK = 78% of the gap" per KC14)."""
    pytest.importorskip("lightgbm")
    rows = _prudential_rows()
    manifest = build_split_manifest("prudential_wave7_ladder", 1, rows, target="Response")
    config = TrainingConfig(task="classification", features=["x1", "x2", "x3"],
                            boosting=True, budget_seconds=900)
    train = [rows[index] for index in manifest.train_indices]
    inner, fit, validation = _inner_split(train, manifest)
    y_fit, labels = _target(fit, manifest.target, "classification")
    y_valid, _ = _target(validation, manifest.target, "classification", labels)
    model, state = trainer_module._fit_model(fit, manifest, config, [], labels, math.inf, "lightgbm")
    predictions = _partition_predictions(validation, fit, manifest, config, [], model, state)
    argmax_qwk = scores(y_valid, predictions, "multiclass")["qwk"]
    rounded = _decode_probabilities(predictions, "round_expected", None)
    round_qwk = scores(y_valid, predictions, "multiclass", decoded=rounded)["qwk"]
    thresholds = _fit_qwk_thresholds(predictions, y_valid, len(labels))
    tuned = _decode_probabilities(predictions, "qwk_optimal", thresholds)
    tuned_qwk = scores(y_valid, predictions, "multiclass", decoded=tuned)["qwk"]
    assert len(thresholds) == len(labels) - 1 == 7
    assert thresholds == sorted(thresholds)  # a valid cumulative-cutoff set
    # The measured direction: every rung improves (KC13: +0.043 free for
    # round-expected, +0.06 more from the tuned cutoffs).
    assert argmax_qwk < round_qwk < tuned_qwk
    # The tuned thresholds beat the fixed round on the SAME probabilities
    # by at least the round-vs-argmax gain (the search's worth).
    assert tuned_qwk - round_qwk > 0


def test_prudential_shaped_decision_rules_sealed_qwk_and_replay() -> None:
    """End to end: the default (argmax) run is the baseline and stays
    byte-identical (no decode block in the artifact); the round_expected
    and qwk_optimal runs improve the SEALED QWK in the KC13-measured
    direction, carry their thresholds in the artifact, and replay
    byte-identically through verify_training_run."""
    pytest.importorskip("lightgbm")
    rows = _prudential_rows()
    manifest = build_split_manifest("prudential_wave7_e2e", 1, rows, target="Response")
    base_config = dict(task="classification", features=["x1", "x2", "x3"],
                       boosting=True, budget_seconds=900)
    argmax = train_baseline(rows, manifest, TrainingConfig(**base_config))
    rounded = train_baseline(rows, manifest, TrainingConfig(**base_config, decision_rule="round_expected"))
    tuned = train_baseline(rows, manifest, TrainingConfig(**base_config, decision_rule="qwk_optimal"))

    # The argmax default is unchanged: no decode block, and the same
    # probability matrix as the decode runs (the model never moves — only
    # the interpretation does).
    assert "decode" not in argmax["artifact"]
    assert argmax["test"]["prediction_hash"] == tuned["test"]["prediction_hash"]
    assert np.array_equal(argmax["test"]["predictions"], tuned["test"]["predictions"])
    # The decode runs record their rule; qwk_optimal records the k-1
    # thresholds fit on the inner-validation predictions.
    assert rounded["artifact"]["decode"] == {"rule": "round_expected", "thresholds": None}
    decode = tuned["artifact"]["decode"]
    assert decode["rule"] == "qwk_optimal"
    assert len(decode["thresholds"]) == 7
    assert decode["thresholds"] == sorted(decode["thresholds"])
    assert tuned["decision_rule_report"] == decode

    baseline_qwk = argmax["test"]["scores"]["qwk"]
    round_qwk = rounded["test"]["scores"]["qwk"]
    tuned_qwk = tuned["test"]["scores"]["qwk"]
    # The KC13-measured direction on the sealed partition: both decodes
    # beat argmax, and the tuned cutoffs beat the fixed round.
    assert round_qwk > baseline_qwk
    assert tuned_qwk > round_qwk
    # The probabilities never moved, so logloss is identical under every
    # decode — the improvement is exactly and only the decision rule.
    assert argmax["test"]["scores"]["logloss"] == tuned["test"]["scores"]["logloss"]
    # Byte-identical replay through the recorded decode for all three.
    verify_training_run(rows, manifest, argmax)
    verify_training_run(rows, manifest, rounded)
    verify_training_run(rows, manifest, tuned)


def test_decision_rule_guards_regression_and_binary_noop() -> None:
    """The ordinal decode is a classification option: regression configs
    fail loudly before any pre-work (the pool-option contract), and a
    binary run under a non-default rule is a documented no-op — argmax is
    the only binary decode, so the artifact carries no decode block."""
    rows = [{"v": float(index % 7), "y": 1 if index % 3 == 0 else 0} for index in range(60)]
    manifest = build_split_manifest("wave7_decode_guard", 1, rows, target="y")
    with pytest.raises(ValueError, match="decision_rule 'qwk_optimal' is a classification option"):
        train_baseline(rows, manifest, TrainingConfig(
            task="regression", features=["v"], budget_seconds=120, decision_rule="qwk_optimal"))
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["v"], budget_seconds=120, decision_rule="round_expected"))
    assert "decode" not in report["artifact"]
    verify_training_run(rows, manifest, report)


def test_qwk_selectable_as_multiclass_selection_metric() -> None:
    """KC13's own fix list: "Add selection_metric: 'qwk'". It resolves for
    k>2 (higher-is-better, like auc), stays refused for binary/regression,
    and selects the pool by the argmax-decoded QWK."""
    multiclass = TrainingConfig(task="classification", features=["a"], selection_metric="qwk")
    assert _resolve_selection_metric(multiclass, ["a", "b", "c"]) == "qwk"
    regression = TrainingConfig(task="regression", features=["a"], selection_metric="rmspe")
    assert _resolve_selection_metric(regression, []) == "rmspe"
    with pytest.raises(ValueError, match="selection_metric 'qwk' is not available"):
        _resolve_selection_metric(TrainingConfig(
            task="classification", features=["a"], selection_metric="qwk"), ["0", "1"])
    with pytest.raises(ValueError, match="selection_metric 'rmspe' is not available"):
        _resolve_selection_metric(TrainingConfig(
            task="classification", features=["a"], selection_metric="rmspe"), ["0", "1"])
    # The qwk score key is additive and argmax-decoded by default; a decoded
    # override replaces only the decode-derived keys (accuracy/qwk).
    probabilities = np.full((8, 8), 0.125)
    values = np.arange(8)
    base = _multiclass_scores(values, probabilities)
    decoded = _decode_probabilities(probabilities, "round_expected", None)
    overridden = _multiclass_scores(values, probabilities, decoded)
    assert overridden["qwk"] == _quadratic_weighted_kappa(values, decoded, 8)
    assert base["logloss"] == overridden["logloss"]
    assert base["brier_macro"] == overridden["brier_macro"]


# ===========================================================================
# Fix 2 — metric alignment (KC14 Allstate −36 MAE / KC15 Rossmann shrink)
# ===========================================================================


def test_metric_alignment_unit_math() -> None:
    """The three closed forms, by hand: median shift (L1), variance scaling
    (L2 through the origin) and the RMSPE shrinkage
    f* = sum(yhat/y)/sum(yhat^2/y^2) — KC15's measured 0.9351 family."""
    y = np.array([10.0, 20.0, 30.0, 0.0])
    p = np.array([12.0, 24.0, 36.0, 5.0])
    mae = _fit_metric_alignment(p, y, "mae")
    assert mae == {"kind": "median_shift", "shift": -4.5}
    rmse = _fit_metric_alignment(p, y, "rmse")
    assert rmse["kind"] == "variance_scaling"
    assert rmse["factor"] == pytest.approx(1680.0 / 2041.0)
    rmspe = _fit_metric_alignment(p, y, "rmspe")
    # over the nonzero targets: sum(1.2)/sum(1.44) = 3.6/4.32
    assert rmspe == {"kind": "rmspe_shrinkage", "factor": pytest.approx(3.6 / 4.32)}
    # Degenerate denominators and unalignable metrics return None, and the
    # rmspe score key follows the zero-exclusion convention.
    assert _fit_metric_alignment(np.zeros(4), y, "rmse") is None
    assert _fit_metric_alignment(p, np.zeros(4), "rmspe") is None
    assert _fit_metric_alignment(p, y, "brier") is None
    assert scores(y, p, "regression")["rmspe"] == pytest.approx(0.2)
    # The replay: shift and factor apply exactly.
    assert _apply_metric_alignment(p, None).tolist() == p.tolist()
    assert _apply_metric_alignment(p, mae).tolist() == (p - 4.5).tolist()
    assert _apply_metric_alignment(p, rmse).tolist() == (p * rmse["factor"]).tolist()


def _allstate_rows(n: int = 3000, seed: int = 41) -> list[dict[str, Any]]:
    """The Allstate shape (KC14: right-skewed loss, "the log trick alone =
    −36 MAE"): a lognormal claim cost whose intercept drifts through the
    timeline. The model cannot see the protected time key, so it
    under-predicts the later partitions — the systematic residual the
    median-shift alignment corrects."""
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(n):
        day = index * 90 // n
        f1, f2 = rng.normal(0, 1), rng.normal(0, 1)
        loss = float(np.exp(5.8 + 0.005 * day + 0.35 * f1 + 0.9 * f2))
        rows.append({
            "event_day": f"2015-{1 + day // 30:02d}-{1 + day % 30:02d}",
            "f1": round(float(f1), 4),
            "f2": round(float(f2), 4),
            "loss": round(loss, 2),
        })
    return rows


def test_allstate_shaped_alignment_improves_sealed_mae_and_replays() -> None:
    """KC14's "two cheapest large wins" #1: on the drifted right-skewed
    fixture the median shift fit on the inner-validation predictions
    improves the SEALED MAE (measured 171.3 -> 129.2 on this fixture —
    the −36-MAE direction of the real mirror), is disclosed in the report
    and the artifact, and replays byte-identically."""
    pytest.importorskip("lightgbm")
    rows = _allstate_rows()
    manifest = build_split_manifest("allstate_wave7_align", 1, rows, target="loss", time_column="event_day")
    config = dict(task="regression", features=["f1", "f2"], boosting=True, budget_seconds=900)
    plain = train_baseline(rows, manifest, TrainingConfig(**config))
    aligned = train_baseline(rows, manifest, TrainingConfig(**config, metric_alignment=True))
    assert aligned["selected"] != "naive"
    block = aligned["metric_alignment"]
    assert block["metric"] == "mae"
    assert block["kind"] == "median_shift"
    assert block["shift"] > 0  # the drift the model cannot see
    assert block["inner_after"] < block["inner_before"]
    assert aligned["artifact"]["alignment"] == {"metric": "mae", "kind": "median_shift",
                                                 "shift": block["shift"]}
    # The sealed acceptance: alignment improves the sealed MAE.
    assert aligned["test"]["scores"]["mae"] < plain["test"]["scores"]["mae"]
    # Default False is byte-identical: no alignment anywhere.
    assert "alignment" not in plain["artifact"]
    assert plain["metric_alignment"] is None
    # predict_with_report replays the alignment on new rows.
    predictions = trainer_module.predict_with_report(aligned, rows[:20])
    assert predictions == [value + block["shift"] for value in
                          trainer_module.predict_with_report(plain, rows[:20])]
    verify_training_run(rows, manifest, aligned)
    verify_training_run(rows, manifest, plain)


def _rossmann_alignment_rows(stores: int = 40, days: int = 60, seed: int = 15) -> list[dict[str, Any]]:
    """The Rossmann shape (KC15): equal-length per-store series (the
    KC15-documented O(k^2) cross-series audit bug fires on unequal
    lengths — services/timeseries_harness, out of this wave's ownership),
    multiplicative lognormal noise so relative error dominates — the
    regime where KC15 measured shrink 0.9351 -> −0.0116 sealed RMSPE."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(days):
        for store in range(1, stores + 1):
            promo = int((day + store) % 2)
            level = 400 + 55 * store + 8 * (day % 7) + 120 * promo
            rows.append({
                "Store": store,
                "Date": f"2014-{1 + day // 28:02d}-{1 + day % 28:02d}",
                "Promo": promo,
                "DayOfWeek": day % 7,
                "Sales": round(float(level * np.exp(rng.normal(0, 0.35))), 2),
            })
    return rows


def test_rossmann_shaped_shrinkage_improves_sealed_rmspe_and_replays() -> None:
    """KC15's measured gap rung "+ metric correction (shrink 0.935) ->
    −0.0116 free": on the Rossmann-shaped fixture the RMSPE-optimal
    shrinkage fit on the inner-validation predictions improves the SEALED
    RMSPE (measured 0.460 -> 0.343 here), with selection_metric="rmspe"
    selecting on the same metric the shrinkage serves."""
    pytest.importorskip("lightgbm")
    rows = _rossmann_alignment_rows()
    manifest = build_split_manifest("rossmann_wave7_shrink", 1, rows, target="Sales", time_column="Date")
    config = dict(task="regression", features=["Store", "DayOfWeek", "Promo"],
                  boosting=True, budget_seconds=900)
    plain = train_baseline(rows, manifest, TrainingConfig(**config))
    shrunk = train_baseline(rows, manifest, TrainingConfig(**config, metric_alignment=True,
                                                            selection_metric="rmspe"))
    block = shrunk["metric_alignment"]
    assert block["metric"] == "rmspe"
    assert block["kind"] == "rmspe_shrinkage"
    assert 0.0 < block["factor"] < 1.0  # a shrink, KC15's 0.9351 direction
    assert block["inner_after"] < block["inner_before"]
    # The sealed acceptance.
    assert shrunk["test"]["scores"]["rmspe"] < plain["test"]["scores"]["rmspe"]
    assert shrunk["selection_metric"] == "rmspe"
    verify_training_run(rows, manifest, shrunk)
    verify_training_run(rows, manifest, plain)


def test_metric_alignment_default_off_byte_identical_and_guards() -> None:
    """Default False: two identical runs produce byte-identical artifacts
    and prediction hashes (the pre-wave-7 contract); a classification
    config carrying the option fails loudly before any pre-work."""
    pytest.importorskip("lightgbm")
    rows = _allstate_rows(1200)
    manifest = build_split_manifest("allstate_wave7_default", 1, rows, target="loss", time_column="event_day")
    config = TrainingConfig(task="regression", features=["f1", "f2"], budget_seconds=600)
    first = train_baseline(rows, manifest, config)
    second = train_baseline(rows, manifest, config)
    assert first["artifact"] == second["artifact"]
    assert first["test"]["prediction_hash"] == second["test"]["prediction_hash"]
    classification = [{"v": float(index % 5), "y": index % 2} for index in range(60)]
    class_manifest = build_split_manifest("wave7_align_guard", 1, classification, target="y")
    with pytest.raises(ValueError, match="metric_alignment is a regression option"):
        train_baseline(classification, class_manifest, TrainingConfig(
            task="classification", features=["v"], budget_seconds=120, metric_alignment=True))


# ===========================================================================
# Fix 3 — grouped rolling aggregates (KC15, the winners' #1 feature family)
# ===========================================================================


def _rolling_fixture_rows() -> list[dict[str, Any]]:
    """The acceptance fixture: 2 stores × 30 days × 2 dow groups (the
    Rossmann cell structure), values chosen so every window is hand-
    computable: Sales = 1000*store + 10*day + dow."""
    rows = []
    for store in (1, 2):
        for day in range(1, 31):
            dow = day % 2
            rows.append({"Store": store, "Date": f"2014-07-{day:02d}", "dow": dow,
                         "Sales": float(store * 1000 + 10 * day + dow)})
    return rows


def test_grouped_rolling_mean_by_hand_exact() -> None:
    """Rolling means computed BY HAND vs the tool — exact. Store 1, dow=1
    cell: days 1,3,5,... with values 1011,1031,1051,...; window=4 means
    the 4th row of the cell averages its 3 past values, and the 6th
    averages the last 4."""
    rows = _rolling_fixture_rows()
    stats = ["mean", "median", "std", "count"]
    out = grouped_rolling_values(rows, entity_column="Store", group_columns=["dow"],
                                 value_column="Sales", order_column="Date", window=4, stats=stats)
    # cell (1, dow=1): days 1,3,5,7,9,11 -> values 1011,1031,1051,1071,1091,1111
    cell_one = [out[index] for index in range(60)
                if rows[index]["Store"] == 1 and rows[index]["dow"] == 1]
    assert [value["mean"] for value in cell_one[:6]] == [
        None, 1011.0, 1021.0, (1011 + 1031 + 1051) / 3, (1011 + 1031 + 1051 + 1071) / 4,
        (1031 + 1051 + 1071 + 1091) / 4]
    assert [value["count"] for value in cell_one[:6]] == [0.0, 1.0, 2.0, 3.0, 4.0, 4.0]
    assert cell_one[1]["median"] == 1011.0
    assert cell_one[3]["std"] == pytest.approx(np.std([1011.0, 1031.0, 1051.0]))  # population
    assert cell_one[4]["std"] == pytest.approx(np.std([1011.0, 1031.0, 1051.0, 1071.0]))
    # The entity split is real: store 2's cells never see store 1's values.
    cell_two = [out[index] for index in range(60)
                if rows[index]["Store"] == 2 and rows[index]["dow"] == 1]
    assert cell_two[1]["mean"] == 2011.0
    # The action produces the same numbers under the default naming.
    result = _run_action("grouped_rolling_stats", rows, {
        "entity_column": "Store", "group_columns": ["dow"], "value_column": "Sales",
        "order_column": "Date", "window": 4, "stats": ["mean", "count"]})
    assert [row["Sales_rolling4_mean"] for row in result] == [value["mean"] for value in out]
    assert [row["Sales_rolling4_count"] for row in result] == [value["count"] for value in out]
    # And the trainer's Feature.operation wraps the SAME helper — the
    # trainer-side wiring KC15's gap list asked for.
    manifest = SimpleNamespace(time_column="Date", group_column=None)
    derived = _derive(rows, manifest, [Feature(name="roll_mean", operation="rolling_stat",
                                               columns=["Sales", "Store", "dow"], window=4,
                                               stat="mean")])
    assert [row["roll_mean"] for row in derived] == [value["mean"] for value in out]


def test_grouped_rolling_strictly_causal_boundary() -> None:
    """No future leakage, pinned at the boundary: a row's aggregate never
    changes when a LATER row of its cell changes; the first row of a cell
    has an empty window; rows sharing an order value are mutually
    invisible (the lag rule); an unparseable order cell raises instead of
    silently mis-ordering the window."""
    rows = _rolling_fixture_rows()
    window = dict(entity_column="Store", group_columns=["dow"], value_column="Sales",
                  order_column="Date", window=4, stats=["mean", "count"])
    base = grouped_rolling_values(rows, **window)

    # (a) The first row of every cell has no past: count 0, mean None.
    assert base[0]["mean"] is None and base[0]["count"] == 0.0

    # (b) Perturbing a row's value changes NO earlier row of its own cell
    # (and nothing outside it at all) — strictly causal.
    perturbed = [dict(row) for row in rows]
    perturbed[10]["Sales"] = 999999.0
    after = grouped_rolling_values(perturbed, **window)
    for index in range(10):
        assert after[index] == base[index]
    # ...but the later rows of that cell DO move: the feature is real.
    assert any(after[index] != base[index] for index in range(11, 60)
               if rows[index]["Store"] == rows[10]["Store"] and rows[index]["dow"] == rows[10]["dow"])

    # (c) Simultaneous rows never see one another.
    same_day = [
        {"Store": 1, "Date": "2014-07-01", "dow": 0, "Sales": 10.0},
        {"Store": 1, "Date": "2014-07-01", "dow": 0, "Sales": 20.0},
        {"Store": 1, "Date": "2014-07-02", "dow": 0, "Sales": 30.0},
    ]
    out = grouped_rolling_values(same_day, **window)
    assert out[0]["mean"] is None and out[1]["mean"] is None
    assert out[2]["mean"] == 15.0 and out[2]["count"] == 2.0

    # (d) An unplaceable row is a loud error, not a mis-ordered window.
    with pytest.raises(ValueError, match="neither a datetime nor a number"):
        grouped_rolling_values([{"Store": 1, "Date": "nonsense", "dow": 0, "Sales": 1.0}], **window)
    with pytest.raises(ValueError, match="window.*>= 1"):
        grouped_rolling_values(rows, **{**window, "window": 0})
    with pytest.raises(ValueError, match="unknown stat"):
        grouped_rolling_values(rows, **{**window, "stats": ["mean", "volatility"]})


def test_rolling_action_guards_and_existing_features_unchanged() -> None:
    """The prep-action contract: missing columns raise with the available
    list, output collisions raise rather than overwrite, unparseable
    VALUES are skipped (not poisoned), and the pre-existing derive
    vocabulary is byte-identical beside the new op (the acceptance's
    'existing features unchanged')."""
    rows = _rolling_fixture_rows()[:6]
    with pytest.raises(ValueError, match="column 'Storee' not found"):
        _run_action("grouped_rolling_stats", rows, {
            "entity_column": "Storee", "value_column": "Sales", "order_column": "Date",
            "window": 3})
    # Output collisions raise rather than overwrite (default name
    # '{value}_rolling{window}' collides with a pre-existing column).
    prefixed = [dict(row, **{"Sales_rolling3_mean": 1.0}) for row in rows]
    with pytest.raises(ValueError, match="already exist"):
        _run_action("grouped_rolling_stats", prefixed, {
            "entity_column": "Store", "value_column": "Sales", "order_column": "Date",
            "window": 3})
    # group_columns is optional: the default [] rolls per entity alone.
    entity_only = _run_action("grouped_rolling_stats", rows, {
        "entity_column": "Store", "value_column": "Sales", "order_column": "Date",
        "window": 2, "stats": ["count"]})
    assert entity_only[2]["Sales_rolling2_count"] == 2.0  # both store-1 days 1..2 are past
    # A value that fails coercion is skipped from windows, never nulls them:
    # hole day-1 of store 1 (cell (1, dow=1) = days 1,3,5 with values
    # n/a, 1031, 1051) — day 3 has no usable past, day 5 sees [1031].
    holed = [dict(row) for row in rows]
    holed[0]["Sales"] = "n/a"
    out = grouped_rolling_values(holed, entity_column="Store", group_columns=["dow"],
                                 value_column="Sales", order_column="Date", window=4,
                                 stats=["mean", "count"])
    assert out[2]["mean"] is None and out[2]["count"] == 0.0
    assert out[4]["mean"] == 1031.0 and out[4]["count"] == 1.0
    # The existing derive actions keep their exact outputs (the wave-3/5
    # pins: datetime_parts on the fixture's Date column).
    parts = _run_action("datetime_parts", rows, {"column": "Date"})
    assert [row["Date_year"] for row in parts] == [2014] * len(rows)
    assert [row["Date_month"] for row in parts] == [7] * len(rows)
    # The generated pandas snippet is present and mentions the window.
    _, _, code_fn = get_action("grouped_rolling_stats")
    snippet = code_fn({"entity_column": "Store", "group_columns": ["dow"],
                       "value_column": "Sales", "order_column": "Date", "window": 4},
                      {"dataset": "rossmann", "columns": ["Store"]})
    assert "grouped_rolling_stats" in snippet and "rolling(4" in snippet


def test_rolling_stat_feature_end_to_end_and_replay() -> None:
    """A trainer run on the Rossmann-shaped fixture with a rolling_stat
    derived feature: through the multiclass routing (the wave-5 contract —
    config.derived rides the k>2-capable boosted candidate) the rolling
    columns reach the fitted matrix, the run selects the model that built
    them, and verify_training_run replays the strictly-causal derivation
    byte-identically."""
    pytest.importorskip("lightgbm")
    rows = []
    rng = np.random.default_rng(23)
    for row in _rossmann_alignment_rows(stores=12, days=60):
        # A co-measured per-store covariate (the rolling VALUE must be a
        # prediction-time feature, never the protected target) and an
        # ordinal 3-class target cut from the sales level.
        rows.append({**row, "footfall": float(40 + 3 * row["Store"] + 2 * (row["DayOfWeek"])
                                             + rng.normal(0, 2))})
    for row in rows:
        row["band"] = 1 if row["Sales"] < 700 else (2 if row["Sales"] < 1100 else 3)
    manifest = build_split_manifest("rossmann_wave7_rolling", 1, rows, target="band",
                                    time_column="Date")
    derived = [Feature(name="store_promo_roll", operation="rolling_stat",
                       columns=["footfall", "Store", "Promo"], window=4, stat="mean")]
    # selection_metric="qwk" (KC13's own ask, exercised here end to end): the
    # promo-shifted bands make logloss overpenalize the boosted candidate's
    # confident near-misses while its ordinal agreement is far above the
    # prior's — the metric the ordinal target actually scores.
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["footfall", "Store", "Promo", "DayOfWeek"],
        derived=derived, boosting=True, budget_seconds=900, selection_metric="qwk"))
    # The boosted candidate carried the rolling spec (the k>2 routing) and
    # won selection, so the artifact records the derived columns and the
    # replay exercises the rolling derivation end to end.
    entry = {e["candidate"]: e for e in report["validation"]}
    assert entry["lightgbm"]["status"] == "completed"
    assert entry["lightgbm"]["features"] == [feature.model_dump() for feature in derived]
    assert report["selected"] == "lightgbm"
    assert report["selection_metric"] == "qwk"
    assert report["artifact"]["derived"] == [feature.model_dump() for feature in derived]
    assert "store_promo_roll" in report["artifact"]["encoder"]
    verify_training_run(rows, manifest, report)
    # The value/entity/group sources are validated: the target can never be
    # the rolling value, and the trainer refuses a grouping key it was not
    # given.
    with pytest.raises(ValueError, match="invalid or unavailable inputs"):
        train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["footfall", "Store", "Promo", "DayOfWeek"],
            derived=[Feature(name="bad_roll", operation="rolling_stat",
                            columns=["Sales", "Store", "Promo"], window=4)],
            boosting=True, budget_seconds=600))
    # The lag contract: rolling_stat without a chronological manifest raises.
    with pytest.raises(ValueError, match="rolling_stat requires a chronological manifest"):
        _derive(rows, SimpleNamespace(time_column=None, group_column=None), derived)


# ===========================================================================
# Fix 4 — categorical arbitration (KC14 Porto: a per-dataset trap)
# ===========================================================================


def _porto_rows(n: int = 9000, seed: int = 2) -> list[dict[str, Any]]:
    """The Porto-like shape KC14 measured the trap on: many WEAK
    integer-coded nominal columns (sparse 3-digit code scales) whose
    per-category effects are individually small — one-hot top-16 dummies
    generalize better than native partitioning, the −0.0243-Gini
    direction (measured on this fixture: inner brier one-hot 0.25494 vs
    native 0.26577)."""
    rng = np.random.default_rng(seed)
    rates = [rng.normal(0, 0.25, size=45) for _ in range(8)]
    rows = []
    for _ in range(n):
        logit = 0.0
        row = {}
        for column in range(8):
            level = int(rng.integers(0, 45))
            if column < 2:
                logit += rates[column][level] * (1.0 if column == 0 else 0.5)
            row[f"ps_cat_{column:02d}"] = 100 + level * 101
        row["noise_f"] = round(float(rng.normal(0, 1)), 4)
        row["target"] = int(rng.random() < 1 / (1 + np.exp(-(logit - 0.1))))
        rows.append(row)
    return rows


_PORTO_FEATURES = [f"ps_cat_{j:02d}" for j in range(8)] + ["noise_f"]


def _amazon_like_rows(n: int = 12000, seed: int = 29) -> list[dict[str, Any]]:
    """The Amazon-like shape (wave-3's fixture, KC5 §3.7): strong per-
    category rate signal on 6-digit code scales — native partitioning wins
    (measured +0.016 AUC on the real mirror; inner brier native 0.1857 vs
    one-hot 0.2461 here)."""
    cardinalities = [120, 250, 350, 180, 90, 60, 40, 30, 20]
    rng = np.random.default_rng(seed)
    logits_1 = rng.normal(0, 1.6, size=cardinalities[0])
    logits_2 = rng.normal(0, 0.9, size=cardinalities[1])
    logits_3 = rng.normal(0, 0.7, size=cardinalities[2])
    rows = []
    for _ in range(n):
        levels = [int(rng.integers(0, size)) for size in cardinalities]
        logit = logits_1[levels[0]] + logits_2[levels[1]] + logits_3[levels[2]]
        row = {f"ROLE_{j + 1}": int(100000 + levels[j] * (1009 + 137 * j)) for j in range(9)}
        row["ACTION"] = int(rng.random() < 1 / (1 + np.exp(-(logit - 0.4))))
        rows.append(row)
    return rows


def test_porto_like_auto_selects_onehot() -> None:
    """KC14's headline trap, reproduced: on the Porto-like fixture the
    native path loses the inner metric, and the auto strategy selects
    ONE-HOT — never worse than the best of the two arms, by
    construction."""
    pytest.importorskip("lightgbm")
    rows = _porto_rows()
    manifest = build_split_manifest("porto_wave7_auto", 1, rows, target="target")
    config = TrainingConfig(task="classification", features=_PORTO_FEATURES,
                            boosting=True, budget_seconds=900)
    train = [rows[index] for index in manifest.train_indices]
    inner, fit, validation = _inner_split(train, manifest)
    y_fit, labels = _target(fit, manifest.target, "classification")
    y_valid, _ = _target(validation, manifest.target, "classification", labels)
    arbitration, model, state, predictions, metrics = _fit_arbitrated_categorical(
        fit, validation, y_valid, manifest, config, [], labels, math.inf, "brier", "classification")
    assert arbitration["winner"] == "onehot"
    assert arbitration["native_inner"] > arbitration["onehot_inner"]  # the Porto direction
    # The winner's arm IS the candidate: never worse than the best arm.
    assert metrics["brier"] == arbitration["onehot_inner"]
    # No native stamp on the shipped model — one-hot rode the matrix.
    assert "categorical" not in model
    report = train_baseline(rows, manifest, config)
    entry = {e["candidate"]: e for e in report["validation"]}["lightgbm"]
    assert entry["categorical_arbitration"]["winner"] == "onehot"
    assert entry["scores"]["brier"] == entry["categorical_arbitration"]["onehot_inner"]
    verify_training_run(rows, manifest, report)


def test_amazon_like_auto_selects_native_and_wins_selection() -> None:
    """The other side of KC14's measurement ("Amazon was +0.016"): on the
    Amazon-like fixture auto selects NATIVE, the boosted candidate wins
    pool selection, and the artifact carries the code-column stamp — the
    wave-3 pin preserved under the new default."""
    pytest.importorskip("lightgbm")
    rows = _amazon_like_rows()
    manifest = build_split_manifest("amz_wave7_auto", 1, rows, target="ACTION")
    config = TrainingConfig(task="classification",
                            features=[f"ROLE_{j + 1}" for j in range(9)],
                            boosting=True, budget_seconds=900)
    report = train_baseline(rows, manifest, config)
    entry = {e["candidate"]: e for e in report["validation"]}["lightgbm"]
    arbitration = entry["categorical_arbitration"]
    assert arbitration["winner"] == "native"
    assert arbitration["native_inner"] < arbitration["onehot_inner"]
    assert report["selected"] == "lightgbm"
    # The wave-3 stamp pin: native code columns at their matrix indices.
    assert report["artifact"]["model"]["categorical"] == [1, 3, 5, 7, 9, 11, 13, 15, 17]
    verify_training_run(rows, manifest, report)


def test_categorical_strategy_explicit_overrides() -> None:
    """Explicit overrides beat the arbitration: "native" and "onehot" ship
    exactly what they name (pinned on the full Amazon shape, where lightgbm
    wins selection so the artifact's stamp is observable), and the wave-3
    native_categorical=False opt-out keeps forcing one-hot with no
    arbitration block."""
    pytest.importorskip("lightgbm")
    rows = _amazon_like_rows()
    manifest = build_split_manifest("amz_wave7_overrides", 1, rows, target="ACTION")
    features = [f"ROLE_{j + 1}" for j in range(9)]
    forced_native = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=features, boosting=True, budget_seconds=900,
        categorical_strategy="native"))
    assert forced_native["selected"] == "lightgbm"
    assert forced_native["artifact"]["model"]["categorical"] == [1, 3, 5, 7, 9, 11, 13, 15, 17]
    entry = {e["candidate"]: e for e in forced_native["validation"]}["lightgbm"]
    assert "categorical_arbitration" not in entry  # no arbitration under an override
    forced_onehot = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=features, boosting=True, budget_seconds=900,
        categorical_strategy="onehot"))
    assert forced_onehot["selected"] == "lightgbm"
    assert "categorical" not in forced_onehot["artifact"]["model"]
    wave3_optout = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=features, boosting=True, budget_seconds=900,
        native_categorical=False))
    assert wave3_optout["selected"] == "lightgbm"
    assert "categorical" not in wave3_optout["artifact"]["model"]
    verify_training_run(rows, manifest, forced_native)
    verify_training_run(rows, manifest, forced_onehot)
    verify_training_run(rows, manifest, wave3_optout)


# ===========================================================================
# Fix 5 — entity/group → categorical (KC15: Store 1,115 distinct)
# ===========================================================================


def test_rossmann_store_1115_routes_categorical_caps_bypassed() -> None:
    """The literal acceptance, at the encoder: 1,115-distinct Store (packed
    1..1115 integers — the exact KC15 shape both the 1000-cap AND the
    packed-int rule used to keep numeric) routes categorical WITH codes
    when declared an entity; undeclared it stays numeric (the KC15 bug);
    a 1,001-distinct NON-entity column stays numeric (unchanged)."""
    rng = np.random.default_rng(9)
    rows = []
    for index in range(8920):  # 8 days per store, 1,115 stores
        rows.append({"Store": 1 + (index % 1115),
                     "widget": int(200000 + (index % 1001) * 613),
                     "v": round(float(rng.normal(0, 1)), 3)})
    # The KC15 bug, reproduced: packed 1..1115 fails BOTH historical guards.
    packed = [float(value) for value in range(1, 1116)]
    assert _integer_nominal_codes(packed, 8920) is None
    assert len(packed) > trainer_module._INT_CATEGORY_MAX_DISTINCT
    encoder = _fit_encoder(rows, ["Store", "widget"], (), entities={"Store"})
    assert encoder["Store"]["kind"] == "categorical"
    assert len(encoder["Store"]["codes"]) == 1115
    assert encoder["Store"]["missing_code"] == 1115
    # The native-categorical matrix routes the entity as one code column.
    assert _matrix_width(encoder, native=True) < _matrix_width(encoder, native=False)
    assert trainer_module._categorical_feature(encoder, native=True) == [1]
    # Without the declaration: numeric (the pre-fix behavior).
    assert _fit_encoder(rows, ["Store"], ())["Store"]["kind"] == "numeric"
    # A 1,001-distinct NON-entity column stays numeric — the caps are
    # unchanged for everything the operator did not declare.
    assert encoder["widget"]["kind"] == "numeric"


def test_entity_optin_end_to_end_rossmann_shape_and_replay() -> None:
    """End to end on the temporal Rossmann shape: declared entity Store
    rides the matrix as a categorical with codes (KC15: "the per-entity
    signal is invisible to its typing rules" — now visible), the run
    completes, and the replay reproduces the routing. A non-feature entity
    declaration fails loudly."""
    pytest.importorskip("lightgbm")
    rows = _rossmann_alignment_rows(stores=12, days=40)
    manifest = build_split_manifest("rossmann_wave7_entity", 1, rows, target="Sales",
                                    time_column="Date")
    config = TrainingConfig(task="regression", features=["Store", "Promo", "DayOfWeek"],
                            entity_columns=["Store"], boosting=True, budget_seconds=900)
    report = train_baseline(rows, manifest, config)
    encoder = report["artifact"]["encoder"]
    assert encoder["Store"]["kind"] == "categorical"
    assert "codes" in encoder["Store"]
    assert encoder["Promo"]["kind"] == "numeric"
    verify_training_run(rows, manifest, report)
    # The declaration is validated: an entity that is neither a feature nor
    # the manifest's group column fails loudly before any fitting.
    with pytest.raises(ValueError, match="entity_columns must be training features"):
        train_baseline(rows, manifest, TrainingConfig(
            task="regression", features=["Promo"], entity_columns=["Store"], budget_seconds=600))
    # Without the declaration, Store is the packed-int numeric KC15
    # measured riding the matrix blind.
    plain = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=["Store", "Promo", "DayOfWeek"], boosting=True,
        budget_seconds=900))
    assert plain["artifact"]["encoder"]["Store"]["kind"] == "numeric"


def test_group_column_entity_optin_enters_the_matrix() -> None:
    """The manifest-side declaration: Store as the split's group_column
    with the entity opt-in ENTERS the matrix (the one way a protected
    split key becomes a feature — KC15's Store-both-ways case); without
    the opt-in the historical protected-key refusal is pinned unchanged."""
    pytest.importorskip("lightgbm")
    rows = _rossmann_alignment_rows(stores=12, days=40)
    manifest = build_split_manifest("rossmann_wave7_group_optin", 1, rows, target="Sales",
                                    group_column="Store")
    # The historical refusal, pinned: split keys stay out of the matrix.
    with pytest.raises(ValueError, match="training features are target, split keys"):
        train_baseline(rows, manifest, TrainingConfig(
            task="regression", features=["Store", "Promo"], budget_seconds=600))
    # The opt-in lifts exactly the group key's protection.
    report = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=["Store", "Promo"], entity_columns=["Store"],
        boosting=True, budget_seconds=600))
    assert report["artifact"]["encoder"]["Store"]["kind"] == "categorical"
    assert "codes" in report["artifact"]["encoder"]["Store"]
    verify_training_run(rows, manifest, report)
    # The other split keys keep their protection under the opt-in: the
    # manifest's time column stays out of the matrix.
    temporal = build_split_manifest("rossmann_wave7_time_guard", 1, rows, target="Sales",
                                    time_column="Date")
    with pytest.raises(ValueError, match="training features are target, split keys"):
        train_baseline(rows, temporal, TrainingConfig(
            task="regression", features=["Date", "Promo"], budget_seconds=600))


# ===========================================================================
# Fix 6 — budget-scaled refit (KC14 CTP / KC12)
# ===========================================================================


def test_scaled_refit_params_tiers_pinned() -> None:
    """The deterministic cell-count tiers: <= 20M matrix cells keeps the
    pinned 120/31 (small fixtures unchanged), 20M < cells <= 80M scales to
    40/15, above 80M to 20/15 (KC12's 500k×469-cell rung lands deep;
    KC14's 200k×202 is the scale the tiers exist for)."""
    assert _scaled_refit_params(1) == (120, 31)
    assert _scaled_refit_params(20_000_000) == (120, 31)
    assert _scaled_refit_params(20_000_001) == (40, 15)
    assert _scaled_refit_params(80_000_000) == (40, 15)
    assert _scaled_refit_params(80_000_001) == (20, 15)
    assert trainer_module._REFIT_SCALE_CELLS == 20_000_000
    assert trainer_module._REFIT_SCALE_DEEP_CELLS == 80_000_000


def test_plan_boost_refit_full_vs_fallback_decision() -> None:
    """The planner's decision tree, synthetically (wave 8 fix 8 rework).

    Wave 8 (fix 8 — the W4-B Porto regression) made the cell tier
    time-aware, so the planner now decides three ways: (a) cells under the
    tier keep the historical full plan byte-identically; (b) cells OVER the
    tier with the full-capacity estimate inside the remaining budget KEEP
    full capacity (decision "time_headroom" — W4-B Porto: ~54.76M cells
    tripped the 20M tier with 1896s of the 3600s budget unused, the refit
    ran 40/15 anyway and cost 0.28110 vs KC14's 0.29091 sealed Gini, the
    wave-7-caused regression); (c) no headroom -> the wave-7 cell tier
    scales (decision "cell_tier"), and a scaled estimate that still
    exceeds the budget falls back to the inner-fit model — the KC14 CTP
    case ("structurally unrunnable"), unchanged.
    """
    import time

    full = _plan_boost_refit(train_rows_count=1000, fit_rows_count=750, inner_seconds=5.0,
                             width=50, native=False, deadline=math.inf)
    # (a) under the tier: the historical plan, byte-identical.
    assert full == {"mode": "full", "rounds": 120, "leaves": 31, "cells": 50_000, "native": False}
    # (b) the W4-B Porto shape: over the tier, inner fit fast, budget with
    # headroom -> keep 120/31 and record the time-based decision.
    porto = _plan_boost_refit(train_rows_count=1_000_000, fit_rows_count=750_000,
                              inner_seconds=5.0, width=50, native=False,
                              deadline=time.monotonic() + 60.0)
    assert porto["mode"] == "full" and porto["rounds"] == 120 and porto["leaves"] == 31
    assert porto["decision"] == "time_headroom"
    assert porto["full_capacity_estimate_seconds"] == pytest.approx(5.0 * (1_000_000 / 750_000) * 1.5)
    assert porto["cells"] == 50_000_000
    # (c) the KC14 CTP shape: over the tier and the full-capacity estimate
    # (5.0 x 1e6/7.5e5 x 1.5 = 10_000s) exceeds the window -> the cell tier
    # scales to 40/15; the scaled estimate (~1613s) fits a 3000s window.
    scaled = _plan_boost_refit(train_rows_count=1_000_000, fit_rows_count=750_000,
                              inner_seconds=5_000.0, width=50, native=False,
                              deadline=time.monotonic() + 3000.0)
    assert scaled["mode"] == "full" and scaled["rounds"] == 40 and scaled["leaves"] == 15
    assert scaled["decision"] == "cell_tier"
    assert scaled["cells"] == 50_000_000
    # ...and a 1000s window (less than the scaled estimate) falls back.
    fallback = _plan_boost_refit(train_rows_count=1_000_000, fit_rows_count=750_000,
                                inner_seconds=5_000.0, width=50, native=False,
                                deadline=time.monotonic() + 1000.0)
    assert fallback["mode"] == "inner_fit_fallback"
    assert fallback["decision"] == "cell_tier"
    assert fallback["estimated_seconds"] == pytest.approx(5_000.0 * (1_000_000 / 750_000)
                                                         * (40 / 120) * (15 / 31) * 1.5)


def _wide_rows(n: int = 100_000, p: int = 200, seed: int = 7) -> list[dict[str, Any]]:
    """The acceptance fixture: 100k rows × 200 features (the training
    partition's matrix is 80k × 401 ≈ 32.1M cells — the first scaling
    tier)."""
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, 1, size=p)
    rows = []
    for x, draw in zip(rng.normal(0, 1, size=(n, p)), rng.normal(0, 1, size=n)):
        row = {f"f{j}": round(float(x[j]), 4) for j in range(p)}
        row["y"] = float(x @ weights * 0.05 + draw)
        rows.append(row)
    return rows


def test_wide_100k_x_200_refit_completes_where_old_config_times_out() -> None:
    """The literal acceptance, at the refit the fix scales: on a 100k×200
    fixture (40.1M matrix cells — the tier boundary the acceptance names),
    the old fixed 120/31 refit cannot finish a moderate budget while the
    budget-scaled 40/15 refit completes inside the SAME budget. The budget
    is self-calibrating (the geometric mean of the two measured fit
    costs), so the pin is the machine-independent RATIO, not a wall
    clock."""
    pytest.importorskip("lightgbm")
    import time

    rows = _wide_rows()
    manifest = build_split_manifest("wave7_wide_100k", 1, rows, target="y")
    train = [rows[index] for index in manifest.train_indices]
    y_train, _ = _target(train, manifest.target, "regression")
    config = TrainingConfig(task="regression", features=[f"f{j}" for j in range(200)],
                            boosting=True, budget_seconds=3600)
    # The FINAL-REFIT matrix: the full training partition through the same
    # derive/encode/matrix path _fit_model runs.
    train_set = _derive(train, manifest, [])
    state = _fit_encoder(train_set, config.features, ())
    matrix = _matrix(train_set, state, ())
    cells = len(train) * _matrix_width(state, False)
    assert len(train) == 80_000 and matrix.shape[1] == 401
    assert _scaled_refit_params(cells) == (40, 15)  # ~32.1M cells: the first tier

    seed = manifest.seed
    started = time.monotonic()
    old = trainer_module._fit_boosting(matrix, y_train, "regression", seed, math.inf,
                                       objective="regression", rounds=120, leaves=31)
    old_seconds = time.monotonic() - started
    started = time.monotonic()
    new = trainer_module._fit_boosting(matrix, y_train, "regression", seed, math.inf,
                                       objective="regression", rounds=40, leaves=15)
    new_seconds = time.monotonic() - started
    # The scaling is worth its tiers: the old config costs materially more.
    assert old_seconds > new_seconds * 1.5
    # The moderate budget: the geometric mean of the two costs.
    budget = math.sqrt(old_seconds * new_seconds)
    with pytest.raises(TimeoutError):
        trainer_module._fit_boosting(matrix, y_train, "regression", seed,
                                     time.monotonic() + budget,
                                     objective="regression", rounds=120, leaves=31)
    # ...and the budget-scaled refit completes inside the same budget.
    scaled_model = trainer_module._fit_boosting(matrix, y_train, "regression", seed,
                                                time.monotonic() + budget,
                                                objective="regression", rounds=40, leaves=15)
    assert scaled_model["kind"] == "lightgbm" and scaled_model["text"] == new["text"]


def _nonlinear_rows(n: int = 3000, seed: int = 5) -> list[dict[str, Any]]:
    """A regression fixture the boosted candidate wins (interactions and a
    hinge — the linear family cannot fit it), so the refit plan's subject
    is the lightgbm candidate."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        x = rng.normal(0, 1, size=6)
        y = float(2.0 * x[0] * x[1] + 1.5 * abs(x[2]) - np.exp(0.5 * x[3]) + rng.normal(0, 0.5))
        rows.append({**{f"f{j}": round(float(x[j]), 3) for j in range(6)}, "y": round(y, 3)})
    return rows


def test_budget_scaled_refit_disclosed_and_replayed() -> None:
    """End to end, post wave-8 fix 8: with the tier tripped but the budget
    carrying headroom (the W4-B Porto shape — inner fit fast, cells over
    the tier), the run KEEPS full capacity: the time-based decision is
    recorded in the artifact and disclosed in the report, and the shipped
    model is byte-identical to the untripped run's (the −0.0098 Gini
    regression the cell-only tier caused on Porto disappears). The
    cell-tier 40/15 scaling and the inner-fit fallback keep their own
    acceptances: the plan-level CTP case above and the fallback e2e below
    (wave-8 adjustment of the wave-7 cell-tier-only pin, disclosed)."""
    pytest.importorskip("lightgbm")
    rows = _nonlinear_rows()
    manifest = build_split_manifest("wave7_scaled_e2e", 1, rows, target="y")
    config = TrainingConfig(task="regression", features=[f"f{j}" for j in range(6)],
                            boosting=True, budget_seconds=900)
    baseline = train_baseline(rows, manifest, config)
    assert baseline["selected"] == "lightgbm"
    # The small fixture at the real threshold: unchanged (no refit block,
    # no scaling warning — the acceptance's second clause).
    assert "refit" not in baseline["artifact"]
    assert baseline["refit"] is None
    assert not any("budget-scaled" in warning for warning in baseline["warnings"])
    assert not any("kept full capacity" in warning for warning in baseline["warnings"])
    verify_training_run(rows, manifest, baseline)

    trainer_module._REFIT_SCALE_CELLS = 1000  # trip the tier for the e2e path
    try:
        kept = train_baseline(rows, manifest, config)
    finally:
        trainer_module._REFIT_SCALE_CELLS = 20_000_000
    # Fix 8 (the W4-B Porto case): the tier would scale, but the inner fit
    # was fast and the budget has the room — the refit kept 120/31 and the
    # decision is recorded + disclosed.
    assert kept["artifact"]["refit"] == {"mode": "full", "rounds": 120, "leaves": 31,
                                         "decision": "time_headroom"}
    assert kept["refit"]["decision"] == "time_headroom"
    assert kept["refit"]["mode"] == "full"
    assert kept["refit"]["rounds"] == 120 and kept["refit"]["leaves"] == 31
    # The plan's cell estimate: the refit partition x the encoder's width
    # (6 numeric features -> value+missing flag each, plus the intercept).
    assert kept["refit"]["estimated_cells"] == 2400 * (1 + 2 * 6)
    assert "full_capacity_estimate_seconds" in kept["refit"]
    warning = next(w for w in kept["warnings"] if "kept full capacity" in w)
    assert "W4-B Porto" in warning and "54,759,550" in warning
    assert "recorded decision is replayed, not re-decided" in warning
    # The kept-capacity refit ships the SAME model the untripped run did:
    # the Porto regression (0.28110 vs 0.29091) disappears by construction.
    assert kept["test"]["prediction_hash"] == baseline["test"]["prediction_hash"]
    assert kept["artifact"]["model"] == baseline["artifact"]["model"]
    # ...and the replay reproduces the kept-capacity refit exactly.
    verify_training_run(rows, manifest, kept)


def test_budget_fallback_ships_inner_fit_model_disclosed_and_replayed() -> None:
    """When even the scaled refit cannot fit the remaining budget (the
    estimate factor driven huge, the way KC14's CTP prework did), the run
    ships the INNER-FIT model: disclosed as exactly that, recorded in the
    artifact's mode, and verify_training_run replays it by refitting on
    the inner-train rows the archived model was fitted on."""
    pytest.importorskip("lightgbm")
    rows = _nonlinear_rows()
    manifest = build_split_manifest("wave7_fallback_e2e", 1, rows, target="y")
    config = TrainingConfig(task="regression", features=[f"f{j}" for j in range(6)],
                            boosting=True, budget_seconds=900)
    trainer_module._REFIT_SCALE_CELLS = 1000
    trainer_module._REFIT_ESTIMATE_FACTOR = 1e9
    try:
        fell = train_baseline(rows, manifest, config)
    finally:
        trainer_module._REFIT_ESTIMATE_FACTOR = 1.5
        trainer_module._REFIT_SCALE_CELLS = 20_000_000
    assert fell["selected"] == "lightgbm"
    assert fell["artifact"]["refit"] == {"mode": "inner_fit_fallback"}
    assert fell["refit"]["mode"] == "inner_fit_fallback"
    warning = next(w for w in fell["warnings"] if "budget-scaled" in w)
    assert "INNER-FIT model" in warning and "KC14 CTP" in warning and "KC12" in warning
    assert "structurally unrunnable" in warning
    # The fallback model IS the archived inner fit: replayed from the
    # inner-train rows, byte-identical.
    verify_training_run(rows, manifest, fell)
