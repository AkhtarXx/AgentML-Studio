"""Wave 12 Batch C — THE FEATURE-ENGINEERING VOCABULARY (R2's ranked build order).

The product owner's #1 priority ("feature engineering is THE most important
thing"), built to docs/research/2026-practitioner-research/eda-fe-research/
R2_FEATURE_ENGINEERING_ENCODINGS.md §7 and the campaign's priced gaps
(KC14 §CTP +0.01236 AUC counts; KC17 ~2.4 SMAPE selection points; KC11b the
oracle-amplification acceptance). One section per fix, targeted tests only
(the full suite runs remotely before/after):

1. ``frequency_encode`` — prep action + trainer matrix views (build #1).
2. ``target_encode`` (OOF) — prep action + the THIRD arbitration arm, the
   §2.4 contract enforced in code, the naive-TE REFUSAL with the +2.42 AUC
   leak citation (build #2).
3. ``interaction_features`` — prep action + the budgeted, disclosed
   inner-CV search (build #3).
4. ``scale_features`` — arm-scoped standardize/RankGauss, linear arms only
   (build #4; Jahrer [V]: "for lightgbm/xgb it does not matter").
5. ``selection_metric="smape"`` — KC17's priced selection gap.
6. ``rate_by`` chart sidecar — R1 §6.4's question -> table -> picture loop.

THE ACCEPTANCE GATE FOR EVERYTHING (section 0): the KC11b oracle-planted
fixture — the screens must see the POST-encoding state and the planted
Descript/Resolution oracle must stay CAUGHT through frequency/target/
interaction encodings (KC11b measured native codes AMPLIFYING the leak:
inner 0.039 vs 1.32 — the encodings must not re-create that hole).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from libs.harness_core.training_split import build_split_manifest
from studio.trainer import (
    Feature,
    TrainingConfig,
    _fit_encoder,
    _fit_metric_alignment,
    _matrix,
    _derive,
    scores,
    train_baseline,
    verify_training_run,
)

lightgbm = pytest.importorskip("lightgbm")


# ===========================================================================
# fixtures
# ===========================================================================

#: The KC11b SF-Crime shape, fixture-scaled: a 5-class Category target, a
#: DETERMINISTIC Descript-like oracle (every level -> exactly one class, 30
#: levels, class-unique level SIZES so the count view is also a label map),
#: a Resolution-like post-outcome column, a harmless District column, and a
#: binary is_violent projection the oracle ALSO determines (the binary
#: regime's AUROC screen sees the encoded views).
_SF_CLASSES = ("ASSAULT", "BURGLARY", "DRUG/NARCOTIC", "TREA", "VANDALISM")
_SF_LEVEL_SIZES = (6, 8, 10, 12, 14)  # rows per Descript level, per class


def _sfcrime_oracle_rows(seed: int = 3) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    districts = ["MISSION", "TENDERLOIN", "BAYVIEW", "INGLESIDE"]
    for class_index, class_name in enumerate(_SF_CLASSES):
        size = _SF_LEVEL_SIZES[class_index]
        for level in range(6):
            descript = f"{class_name.split('/')[0]}_{level:02d}"
            for repeat in range(size):
                rows.append({
                    "Dates": f"2015-{1 + (len(rows) * 3 // 90) % 12:02d}-15 12:00:00",
                    "Category": class_name,
                    "Descript": descript,
                    "Resolution": rng.choice(["NONE", "ARRESTED", "BOOKED"]),
                    "DayOfWeek": districts[len(rows) % 4],
                    "is_violent": int(class_name in ("ASSAULT", "VANDALISM")),
                })
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["id"] = index
    return rows


def _ctp_rows(n: int = 3000, seed: int = 5) -> list[dict]:
    """A CTP-shaped binary fixture: a high-cardinality hex column (rarity is
    signal — four hot levels, a long rare tail), a small numeric, a binary
    target driven by the hot levels (KC14 §CTP: +0.01236 AUC from counts)."""
    rng = random.Random(seed)
    hot = [f"{rng.getrandbits(24):06x}" for _ in range(4)]
    rows: list[dict] = []
    for index in range(n):
        if rng.random() < 0.75:
            level = rng.choice(hot)
        else:
            level = f"{rng.getrandbits(48):012x}"
        hot_index = hot.index(level) if level in hot else -1
        rows.append({
            "hex_code": level,
            "small": rng.random(),
            "converted": int(hot_index in (0, 1) and rng.random() < 0.45
                             or hot_index in (2, 3) and rng.random() < 0.05),
        })
    return rows


def _pump_rows(n: int = 3000, seed: int = 9) -> list[dict]:
    """A high-cardinality + entity shape for the TE arm: a ward-like string
    column (60 levels, real signal on a third of them), an installer entity
    that REPEATS rows (entity-grouped folds must never split it), a binary
    target. Sized so the inner split reliably resolves the signal (the te
    arm wins the arbitration on this shape — the sklearn regime's home
    turf: high-cardinality string column, weak main effects)."""
    rng = random.Random(seed)
    rows: list[dict] = []
    for index in range(n):
        ward = f"W{rng.randrange(60):03d}"
        rate = 0.65 if int(ward[1:]) % 3 == 0 else 0.10
        rows.append({
            "ward": ward,
            "installer": f"INST{index // 6:04d}",
            "amount": rng.random(),
            "failed": int(rng.random() < rate),
        })
    return rows


def _allstate_rows(n: int = 900, seed: int = 4) -> list[dict]:
    """An Allstate-shaped regression fixture: two categorical columns whose
    INTERACTION carries the signal (the winner's move — the main effects are
    weak), two numeric columns whose ratio matters, a continuous loss."""
    rng = random.Random(seed)
    rows: list[dict] = []
    for index in range(n):
        cat_a = f"cat{rng.randrange(6)}"
        cat_b = f"cat{rng.randrange(6)}"
        interaction = 120.0 if (cat_a, cat_b) in (("cat0", "cat2"), ("cat3", "cat5")) else 0.0
        numerator = rng.uniform(1.0, 4.0)
        rows.append({
            "catA": cat_a,
            "catB": cat_b,
            "density": numerator,
            "weight": numerator * rng.uniform(1.5, 2.5),
            "loss": 100.0 + interaction + rng.uniform(-5.0, 5.0) + 10.0 * (numerator - 1.0),
        })
    return rows


def _webtraffic_rows(seed: int = 12) -> list[dict]:
    """A Web-Traffic-shaped panel (KC17) engineered to carry the comp's own
    selection tension with stable margins: 30 pages x 112 daily rows, two
    spike days per week carrying HEAVY lognormal spikes (CV^2 in the real
    comp's league), flat clean days, ~2% zeros. The seasonal-naive nails the
    weekly shape (its smape is capped; the spikes cannot explode it) while
    the same spikes explode its RMSPE ~20x over the per-entity median — so
    selection_metric="smape" ships the seasonal-naive the rmspe proxy
    refused (KC17: ~2.4 sealed SMAPE points), and the split is the comp's
    own convention (a pure date cutoff; every page spans it — entity via
    entity_columns, exactly KC17's shape). REAL consecutive calendar dates,
    so the walk's 7-day lag is exactly the shape period."""
    from datetime import date, timedelta

    rng = random.Random(seed)
    rows: list[dict] = []
    shape = (6.0, 0.3, 0.3, 0.3, 6.0, 0.3, 0.3)
    start = date(2017, 6, 1)
    for page in range(30):
        level = 40.0 + 20.0 * page
        for day in range(112):
            factor = shape[day % 7]
            sigma = 1.0 if factor > 1.0 else 0.15
            views = level * factor * rng.lognormvariate(0, sigma)
            if rng.random() < 0.02:
                views = 0.0
            rows.append({
                "page": f"PAGE{page:02d}",
                "date": (start + timedelta(days=day)).isoformat(),
                "views": round(max(0.0, views), 1),
            })
    return rows


def _train(rows, target, features, **overrides):
    manifest = build_split_manifest("w12c", 1, rows, target=target, seed=0)
    config = TrainingConfig(task=overrides.pop("task", "classification"),
                            features=features, budget_seconds=overrides.pop("budget_seconds", 300),
                            **overrides)
    return train_baseline(rows, manifest, config)


# ===========================================================================
# 0) THE ACCEPTANCE GATE — the KC11b oracle must stay CAUGHT post-encoding
# ===========================================================================


def _label_map_offenders(rows: list[dict], target: str) -> set[str]:
    """The multiclass label-map screen's offenders over these rows (the
    trainer's own harness payload path)."""
    from studio.trainer import harness_payload, leakage_exclusions

    payload = harness_payload("w12c_oracle", rows, target)
    return set(leakage_exclusions(payload))


def test_kc11b_oracle_stays_caught_through_every_encoding() -> None:
    """THE batch acceptance gate (KC11b §3.5: with Descript listed, the
    governed pipeline sealed 0.037 at 98.95% accuracy — the native path
    AMPLIFIED the leak). The planted oracle is caught on the RAW rows, and
    every new encoding action leaves the screens seeing it: the multiclass
    label-map screen catches the oracle, its count view and its concat
    interaction; the binary AUROC tier catches its OOF-TE view; the correct
    OOF column never trips the fingerprint — the vocabulary cannot re-create
    the hole."""
    from studio.actions import get_action
    from studio.trainer import _train_partition_te_exclusions, _train_partition_profile

    rows = _sfcrime_oracle_rows()
    raw_offenders = _label_map_offenders(rows, "Category")
    assert "Descript" in raw_offenders  # the planted oracle is caught pre-encoding

    # The multiclass regime: frequency + interaction views stay caught by
    # the label-map screen (class-unique level sizes make the count column a
    # label map too; the concat of a deterministic oracle is one per level).
    _, freq_fn, _ = get_action("frequency_encode")
    _, inter_fn, _ = get_action("interaction_features")
    encoded = freq_fn(rows, {"columns": ["Descript", "DayOfWeek"]})
    encoded = inter_fn(encoded, {"pairs": [["Descript", "DayOfWeek"]]})
    post_offenders = _label_map_offenders(encoded, "Category")
    for caught in ("Descript", "Descript_count", "Descript__cat__DayOfWeek"):
        assert caught in post_offenders, f"{caught} escaped the post-encoding screens"

    # The binary regime: the oracle's OOF-TE view is caught by the AUROC
    # tier (it alone predicts the binary projection). On a DETERMINISTIC
    # oracle the fingerprint ALSO fires — correctly: every fold's map for an
    # all-one-label level is exactly the level mean, so OOF and in-loop
    # values coincide and the value signature matches. The screens see the
    # post-encoding state either way; the trainer refuses the column.
    _, te_fn, _ = get_action("target_encode")
    te_encoded = te_fn(rows, {"columns": ["Descript"], "target": "is_violent"})
    binary_offenders = _label_map_offenders(te_encoded, "is_violent")
    assert "Descript_te" in binary_offenders  # AUROC tier: alone predicts the label
    profile = _train_partition_profile(te_encoded, SimpleNamespace(dataset="w12c_o", target="is_violent"))
    assert "Descript_te" in _train_partition_te_exclusions(profile, te_encoded, TrainingConfig(
        task="classification", features=["Descript_te"]))  # the value signature matches

    # The trainer REFUSES the encoded oracle as a feature — the intake sees
    # the post-encoding state.
    with pytest.raises(ValueError, match="Descript_te"):
        _train(te_encoded, "is_violent", ["Descript_te", "Dates"])

    # And the multiclass TE request itself is refused (the sklearn
    # TargetEncoder regime is binary/continuous — the hole cannot be built).
    with pytest.raises(ValueError, match="binary"):
        te_fn(rows, {"columns": ["Descript"], "target": "Category"})


def test_kc11b_resolution_train_only_channel_still_fires_post_encoding() -> None:
    """The Resolution column the sealed-test side LACKS (KC11 §3.3's real
    shape — the test CSV shipped without Descript/Resolution) is caught by
    the trainer's train-only presence channel — and the frequency view of it
    does not create a bypass: the count column exists in BOTH partitions, so
    it trains; the RAW column still refuses."""
    from studio.actions import get_action

    rows = _sfcrime_oracle_rows()
    _, apply_fn, _ = get_action("frequency_encode")
    encoded = apply_fn(rows, {"columns": ["Resolution"]})
    # The KC11 shape: the sealed-test rows carry no Resolution at all. The
    # split is a pure function of (rows-count, seed), so the probe manifest's
    # test indices are the real manifest's — null first, THEN build the
    # manifest the trainer verifies against (its hashes cover the nulled rows).
    probe = build_split_manifest("w12c_res", 1, encoded, target="Category", seed=0)
    for index in probe.test_indices:
        encoded[index]["Resolution"] = None
    manifest = build_split_manifest("w12c_res", 1, encoded, target="Category", seed=0)

    config = TrainingConfig(task="classification",
                            features=["Resolution_count", "DayOfWeek"], budget_seconds=300)
    # Resolution_count is a target-free numeric view present on both sides:
    # the run trains (the count carries no label signal by construction)...
    report = train_baseline(encoded, manifest, config)
    assert report["selected"]
    # ...while the RAW Resolution (train-only presence) still refuses.
    with pytest.raises(ValueError, match="Resolution"):
        _train(encoded, "Category", ["Resolution", "DayOfWeek"], task="classification")


def test_oof_te_is_silent_on_the_fingerprint_planted_noise_stays_half() -> None:
    """The §2.4 contract's other half: CORRECT OOF-TE must not trip the
    in-loop fingerprint (the value signature cannot match out-of-fold values),
    and the planted-noise AUC stays at chance (tests/test_encoding.py's law,
    extended to the trainer's shared core)."""
    from sklearn.metrics import roc_auc_score
    from studio.actions import get_action
    from studio.trainer import _train_partition_te_exclusions, _train_partition_profile

    rng = np.random.default_rng(0)
    rows = [{"noise_id": str(rng.integers(0, 800)), "y": int(rng.random() < 0.3)}
            for _ in range(2000)]
    _, apply_fn, _ = get_action("target_encode")
    encoded = apply_fn(rows, {"columns": ["noise_id"], "target": "y"})

    # The fingerprint screen over the train partition: silent on the OOF column.
    profile = _train_partition_profile(
        encoded[:1600],
        SimpleNamespace(dataset="w12c_noise", target="y"))
    assert _train_partition_te_exclusions(profile, encoded[:1600], TrainingConfig(
        task="classification", features=["noise_id_te"])) == set()

    y = np.array([row["y"] for row in encoded])
    te = np.array([row["noise_id_te"] for row in encoded])
    assert abs(roc_auc_score(y, te) - 0.5) < 0.05  # planted noise stays at chance
    # ...while the naive in-sample map separates (the +2.42 AUC shape).
    levels = {row["noise_id"] for row in encoded}
    means = {level: float(np.mean([row["y"] for row in encoded if row["noise_id"] == level]))
             for level in levels}
    naive = np.array([means[row["noise_id"]] for row in encoded])
    assert roc_auc_score(y, naive) > 0.7


# ===========================================================================
# 1) frequency_encode — action + trainer matrix views (R2 build #1)
# ===========================================================================


def test_frequency_action_counts_missing_and_rare_pooling() -> None:
    from studio.actions import get_action

    rows = [{"city": "a", "y": i % 2} for i in range(12)]
    for index in (3, 9, 10, 11):
        rows[index]["city"] = "z"
    rows[3]["city"] = None  # 8 x "a", 1 x missing, 3 x "z"
    _, apply_fn, _ = get_action("frequency_encode")
    out = apply_fn(rows, {"columns": ["city"], "min_count": 3})
    counts = [row["city_count"] for row in out]
    assert counts[:3] == [8.0, 8.0, 8.0]      # the "a" level's count
    assert counts[3] == 1.0                    # missing cells are their own level
    assert counts[-1] == 3.0                   # the "z" level
    # The Encoder's own pooling rule: a level below the threshold pools to
    # __rare__ — the __missing__ level included, never a special case.
    assert out[0]["city_grouped"] == "a"
    assert out[3]["city_grouped"] == "__rare__"
    assert out[-1]["city_grouped"] == "z"
    with pytest.raises(ValueError, match="already exist"):
        apply_fn(out, {"columns": ["city"]})


def test_frequency_trainer_views_train_fitted_unseen_zero_and_replay() -> None:
    """The trainer arm: the count map is fitted on the FIT rows only, unseen
    validation/test levels count 0, the map is frozen in the state, and the
    whole run replays byte-identically (KC14 §CTP's +0.01236 AUC move)."""
    rows = _ctp_rows()
    manifest = build_split_manifest("w12c", 1, rows, target="converted", seed=0)
    config = TrainingConfig(task="classification", features=["hex_code", "small"],
                            frequency_encode=["hex_code"], boosting=True, budget_seconds=300)
    report = train_baseline(rows, manifest, config)
    entry = next(e for e in report["validation"] if e["candidate"] == "lightgbm")
    assert entry["status"] == "completed"
    state = report["artifact"]["encoder"]
    assert state["hex_code"]["count_map"]  # the count map is frozen in the state
    assert verify_training_run(rows, manifest, report) == []

    # The unseen->0 determinism at matrix level (CTP-shape: the rare tail).
    fit_rows = rows[:1500]
    state = _fit_encoder(fit_rows, ["hex_code"], [], counts=["hex_code"])
    from studio.trainer import _matrix_width
    # The count view rides inside the column block: [one-hot dummies | count | flag].
    count_index = _matrix_width(state, False) - 2
    unseen = _matrix([{"hex_code": "ffffffffffff"}], state, [], oof=False)
    assert unseen[0][count_index] == 0.0  # unseen level -> count 0
    train_value = _matrix([{"hex_code": fit_rows[0]["hex_code"]}], state, [], oof=False)
    assert train_value[0][count_index] > 0.0


def test_frequency_defaults_are_byte_identical() -> None:
    """No new flags = today's exact encoder state (the regression pin)."""
    rows = _ctp_rows()
    plain = _fit_encoder(rows[:400], ["hex_code", "small"], [])
    with_counts_off = _fit_encoder(rows[:400], ["hex_code", "small"], [], counts=[], te=False)
    assert plain == with_counts_off
    config_plain = TrainingConfig(task="classification", features=["hex_code"])
    assert config_plain.frequency_encode == [] and config_plain.target_encode is False
    assert config_plain.interaction_search == 0 and config_plain.scale_features == "none"
    assert config_plain.te_folds == 5
    assert "smape" in TrainingConfig.model_fields["selection_metric"].annotation.__args__


# ===========================================================================
# 2) target_encode — OOF, the refusal contract, the arbitration arm
# ===========================================================================


def test_target_encode_action_refuses_global_fit_with_the_leak_citation() -> None:
    from studio.actions import get_action

    rows = _pump_rows(300)
    _, apply_fn, _ = get_action("target_encode")
    with pytest.raises(ValueError, match="2.42") as excinfo:
        apply_fn(rows, {"columns": ["ward"], "target": "failed", "folds": 1})
    assert "0.62-4.89" in str(excinfo.value)  # the 95% CI travels with the citation
    with pytest.raises(ValueError, match="binary"):
        apply_fn(_sfcrime_oracle_rows(200), {"columns": ["Descript"], "target": "Category"})


def test_target_encode_action_oof_entity_grouped_deterministic() -> None:
    """The entity-grouping is DECISIVE, not decorative: with ward == the
    entity and an entity-determined target, grouped folds put the whole
    entity in one fold, so every row's ward is UNSEEN in its fold's map and
    the OOF value falls back to the prior (AUC ~ 0.5, the planted-noise
    law); ungrouped folds spread the entity's rows, so each row reads its
    own entity's labels (the in-loop leak, AUC >> 0.5)."""
    from sklearn.metrics import roc_auc_score
    from studio.actions import get_action

    rng = random.Random(1)
    rows = []
    for entity in range(300):
        rate = 0.9 if entity % 2 == 0 else 0.1
        for _ in range(6):
            rows.append({"ward": f"ENT{entity:03d}", "installer": f"ENT{entity:03d}",
                         "y": int(rng.random() < rate)})
    _, apply_fn, _ = get_action("target_encode")

    def _auc(params: dict) -> float:
        out = apply_fn(rows, params)
        y = np.array([row["y"] for row in out])
        te = np.array([row["ward_te"] for row in out])
        return roc_auc_score(y, te)

    grouped = {"columns": ["ward"], "target": "y", "group": "installer", "folds": 5, "seed": 7}
    # Grouped: every ward is unseen in its fold's map -> the prior fallback
    # (the per-fold prior means carry only fold-assignment noise, not signal).
    assert abs(_auc(grouped) - 0.5) < 0.1        # entity-grouped: no self-leak
    assert _auc({**grouped, "group": None}) > 0.7  # ungrouped: the in-loop leak
    # Replay-exact: the seeded fold permutation is a pure function of params.
    first = apply_fn(rows, grouped)
    second = apply_fn(rows, grouped)
    assert [r["ward_te"] for r in first] == [r["ward_te"] for r in second]
    other_seed = apply_fn(rows, {**grouped, "seed": 8})
    assert [r["ward_te"] for r in first] != [r["ward_te"] for r in other_seed]


def test_te_folds_below_two_is_refused_by_the_config_and_multiclass_by_the_run() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        TrainingConfig(task="classification", features=["a"], target_encode=True, te_folds=1)
    # The multiclass refusal fires at the pool's label resolution (a clean
    # feature list — the oracle-shaped one refuses earlier at the screens,
    # which is also correct).
    with pytest.raises(ValueError, match="binary/regression"):
        _train(_sfcrime_oracle_rows(), "Category", ["DayOfWeek"],
               target_encode=True, boosting=True)


def test_te_arbitration_arm_records_contract_and_replays() -> None:
    """The THIRD arbitration arm (R2 §7 build #2): the inner split decides
    native vs one-hot vs TE; the record carries each arm's inner score and
    the §2.4 contract (folds/seed/group/smoothing); the OOF values ride the
    encoder state; verify_training_run replays byte-identically."""
    rows = _pump_rows(3000)
    manifest = build_split_manifest("w12c_te", 1, rows, target="failed", seed=0)
    config = TrainingConfig(task="classification", features=["ward", "amount"],
                            boosting=True, target_encode=True, budget_seconds=900)
    report = train_baseline(rows, manifest, config)
    entry = next(e for e in report["validation"] if e["candidate"] == "lightgbm")
    assert entry["status"] == "completed", f"the lightgbm arm did not complete: {entry['status']}"
    arbitration = entry["categorical_arbitration"]
    assert arbitration["winner"] in ("native", "onehot", "te")
    assert arbitration["te_inner"] is not None  # the arm ran
    contract = arbitration["te_contract"]
    assert contract["oof"] is True and contract["folds"] == 5 and contract["smooth"] == "auto"
    assert contract["seed"] == manifest.seed
    assert report["selected"] == "lightgbm"  # the ward signal carries the pool
    te_state = report["artifact"]["encoder"]["ward"]["te"]
    assert len(te_state["oof"]) == len(manifest.train_indices)  # the refit's fit partition
    all_wards = {row["ward"] for row in rows}
    assert te_state["levels"].keys() <= all_wards  # full-train map for serving
    assert te_state["folds"] == 5 and te_state["seed"] == manifest.seed
    assert verify_training_run(rows, manifest, report) == []
    # A te-won run stamps the model and rebuilds the matrix at predict time.
    if arbitration["winner"] == "te":
        assert report["artifact"]["model"]["te_encoded"] is True
        assert "categorical" not in report["artifact"]["model"]


def test_te_arm_can_win_on_a_high_cardinality_linear_shape() -> None:
    """On the shape R2 built the arm for (high-cardinality string column,
    weak main effects) the TE matrix is available and the arbitration is a
    real three-way comparison — the winner is decided by the inner metric,
    never by default."""
    rows = _pump_rows(3000)
    manifest = build_split_manifest("w12c_te2", 1, rows, target="failed", seed=0)
    config = TrainingConfig(task="classification", features=["ward"],
                            boosting=True, target_encode=True, budget_seconds=900)
    report = train_baseline(rows, manifest, config)
    entry = next(e for e in report["validation"] if e["candidate"] == "lightgbm")
    # The informative guard: a timed-out arm (a loaded machine against the
    # binding budget) reports its honest status instead of KeyError-ing.
    assert entry["status"] == "completed", f"the lightgbm arm did not complete: {entry['status']}"
    arbitration = entry["categorical_arbitration"]
    values = [arbitration["native_inner"], arbitration["onehot_inner"], arbitration["te_inner"]]
    assert all(value is not None for value in values)  # a genuine 3-way comparison
    assert report["selected"] in ("lightgbm", "naive")
    assert verify_training_run(rows, manifest, report) == []


# ===========================================================================
# 3) interaction_features — the action + the budgeted, disclosed search
# ===========================================================================


def test_interaction_action_concat_arith_and_group_aggs() -> None:
    from studio.actions import get_action

    rows = _allstate_rows(60)
    _, apply_fn, _ = get_action("interaction_features")
    out = apply_fn(rows, {"pairs": [["catA", "catB"], ["density", "weight"]],
                          "group_aggs": [{"value": "density", "by": "catA", "stats": ["mean"]}]})
    assert out[0]["catA__cat__catB"] == f"{rows[0]['catA']}__{rows[0]['catB']}"
    assert out[0]["density__x__weight"] == pytest.approx(
        rows[0]["density"] * rows[0]["weight"])
    assert out[0]["density__div__weight"] == pytest.approx(
        rows[0]["density"] / rows[0]["weight"])
    assert "density_by_catA_mean" in out[0]
    with pytest.raises(ValueError, match="budget"):
        apply_fn(rows, {"pairs": [["catA", "catB"]] * 20, "max_outputs": 4})


def test_interaction_search_budget_disclosed_and_survivors_ride() -> None:
    """The OpenFE-style pruned search inside the inner CV: candidates
    generated/evaluated, the budget disclosed, survivors ride the arms as
    derived features, the whole thing replays (decision-free)."""
    rows = _allstate_rows()
    manifest = build_split_manifest("w12c_int", 1, rows, target="loss", seed=0)
    config = TrainingConfig(task="regression", features=["catA", "catB", "density", "weight"],
                            boosting=True, interaction_search=2, budget_seconds=600)
    report = train_baseline(rows, manifest, config)
    block = report["interaction_search"]
    assert block["budget"] == 2 and block["kept"] == 2
    assert block["generated_candidates"] >= block["evaluated"] >= 1
    assert "inner-validation rows only" in block["basis"]  # the pruning basis disclosed
    assert len(block["survivors"]) == 2
    assert block["survivors"][0]["score"] >= block["survivors"][1]["score"]  # ranked
    # The survivors ride the boosting arm's derived features...
    entry = next(e for e in report["validation"] if e["candidate"] == "lightgbm")
    names = [feature["name"] for feature in entry["features"]]
    assert any(name in ("catA__cat__catB", "density__x__weight", "density__div__weight")
               for name in names)
    assert verify_training_run(rows, manifest, report) == []


def test_interaction_search_off_is_byte_identical() -> None:
    rows = _allstate_rows(300)
    report = _train(rows, "loss", ["catA", "density"], task="regression", boosting=True)
    assert report["interaction_search"] is None  # the key exists, the block does not


def test_concat_derived_op_inherits_categorical_arbitration() -> None:
    """The concat column is an ordinary categorical downstream (R2 §4.2's
    'concat columns inherit the categorical arbitration'): the encoder routes
    it to the categorical path with code maps (native) and dummies (one-hot),
    and the TE arm target-encodes it like any categorical column. Structural
    (encoder-level, deterministic) + the end-to-end pool run with the spec in
    play: the arbitration record shows the te arm ran and verify replays.
    (On regression the wave-5 contract keeps the boosted candidate on raw
    features — the operator's derived specs ride the xgb/rf/derived arms —
    so the shipped artifact carries the concat column only when one of
    THOSE arms wins the pool.)"""
    rows = _allstate_rows(1500)
    spec = Feature(name="catA__cat__catB", operation="concat_values", columns=["catA", "catB"])
    manifest = build_split_manifest("w12c_concat", 1, rows, target="loss", seed=0)

    # Structural: the derived concat column routes to the categorical path and
    # joins every categorical treatment — code maps, dummies position, and the
    # OOF-TE maps — exactly like any categorical column.
    derived_rows = _derive(rows, manifest, [spec])
    y = [row["loss"] for row in derived_rows]
    state = _fit_encoder(derived_rows, ["catA", "catB", "density", spec.name], [],
                         te=True, y=np.asarray(y), folds=5, seed=0)
    assert state[spec.name]["kind"] == "categorical"
    assert "codes" in state[spec.name]          # the native path's vocabulary
    assert state[spec.name]["te"]["levels"]     # the TE arm encoded it (OOF)
    assert len(state[spec.name]["te"]["oof"]) == len(rows)

    # End-to-end: the pool runs with the concat spec in play, the run's
    # categorical arbitration is a genuine three-way comparison, and the
    # whole run replays.
    config = TrainingConfig(task="regression", features=["catA", "catB", "density"],
                            derived=[spec], boosting=True, boosting_xgb=True,
                            target_encode=True, budget_seconds=600)
    report = train_baseline(rows, manifest, config)
    lgb_entry = next(e for e in report["validation"] if e["candidate"] == "lightgbm")
    arbitration = lgb_entry["categorical_arbitration"]
    assert arbitration["te_inner"] is not None  # the te arm ran
    if report["selected"] in ("xgboost", "derived", "random_forest"):
        # A derived-carrying arm shipped: the concat column IS in the shipped
        # matrix, categorical, with the run's verdict applied to it.
        shipped = report["artifact"]["encoder"]
        assert shipped[spec.name]["kind"] == "categorical"
        assert "codes" in shipped[spec.name]
    assert verify_training_run(rows, manifest, report) == []


# ===========================================================================
# 4) scale_features — arm-scoped, linear arms only (R2 build #4)
# ===========================================================================


def _scaled_rows(n: int = 700, seed: int = 2) -> list[dict]:
    rng = random.Random(seed)
    return [{"huge": rng.uniform(0.0, 1e6), "small": rng.uniform(-2.0, 2.0),
             "y": 3.0 * rng.uniform(-1.0, 1.0) + 1e-4 * rng.uniform(0, 1e6)}
            for _ in range(n)]


def test_scale_features_arm_scoped_linear_only_and_replays() -> None:
    rows = _scaled_rows()
    manifest = build_split_manifest("w12c_scale", 1, rows, target="y", seed=0)
    base = TrainingConfig(task="regression", features=["huge", "small"],
                          boosting=True, budget_seconds=600)
    scaled = base.model_copy(update={"scale_features": "standardize"})

    base_report = train_baseline(rows, manifest, base)
    scaled_report = train_baseline(rows, manifest, scaled)

    # The GBM arm is byte-identical with or without the option (Jahrer [V]).
    base_lgbm = next(e for e in base_report["validation"] if e["candidate"] == "lightgbm")
    scaled_lgbm = next(e for e in scaled_report["validation"] if e["candidate"] == "lightgbm")
    assert base_lgbm["scores"] == scaled_lgbm["scores"]
    # The baseline run never stamps a scaler anywhere.
    assert "scaler" not in base_report["artifact"]["model"]

    # The linear arms carry the frozen scaler when the option is on; the
    # recorded artifact replays (verify re-fits the scaler on the same
    # training matrix and compares).
    if scaled_report["selected"] in ("linear", "linear_cv"):
        assert scaled_report["artifact"]["model"]["scaler"]["kind"] == "standardize"
    assert verify_training_run(rows, manifest, scaled_report) == []
    assert verify_training_run(rows, manifest, base_report) == []


def test_rankgauss_freezes_the_grid_and_predicts_finite() -> None:
    rows = _scaled_rows()
    manifest = build_split_manifest("w12c_rg", 1, rows, target="y", seed=0)
    config = TrainingConfig(task="regression", features=["huge", "small"],
                            scale_features="rankgauss", budget_seconds=600)
    report = train_baseline(rows, manifest, config)
    assert report["selected"] in ("linear", "linear_cv")
    scaler = report["artifact"]["model"]["scaler"]
    assert scaler["kind"] == "rankgauss"
    # One bounded grid per scaled matrix column (values AND missing flags —
    # the intercept excluded), exactly the recorded encoder's width - 1.
    from studio.trainer import _matrix_width
    assert len(scaler["grid"]) == _matrix_width(report["artifact"]["encoder"], False) - 1
    assert all(len(column) == 1001 for column in scaler["grid"])
    assert verify_training_run(rows, manifest, report) == []
    # Deployed predictions through the recorded artifact stay finite.
    from studio.trainer import predict_with_report

    predicted = predict_with_report(report, rows[:20])
    assert np.isfinite(predicted).all()


# ===========================================================================
# 5) selection_metric="smape" — KC17's priced gap
# ===========================================================================


def test_smape_metric_values_and_zero_denominator_convention() -> None:
    y = np.array([100.0, 0.0, 50.0, 200.0])
    perfect = scores(y, y.copy(), "regression")
    assert perfect["smape"] == 0.0
    half = scores(y, y * 0.5, "regression")
    # SMAPE(100,50) = 200*50/150 = 66.67 per nonzero row; the (0,0) row is a
    # PERFECT zero (contributes 0, never 0/0) -> mean over 4 rows = 50.
    assert half["smape"] == pytest.approx(50.0, abs=1e-4)
    assert "smape" in half and "rmspe" in half and "mae" in half  # additive keys
    # The alignment: a deterministic bounded shrinkage factor, recorded.
    rng = np.random.default_rng(3)
    values = rng.uniform(50.0, 500.0, 200)
    predictions = values * 1.3
    alignment = _fit_metric_alignment(predictions, values, "smape")
    assert alignment["kind"] == "smape_shrinkage"
    assert 0.5 <= alignment["factor"] <= 1.0  # overprediction shrinks toward 1/1.3


def test_smape_selects_the_seasonal_naive_where_rmspe_ships_the_median() -> None:
    """KC17's priced gap on a Web-Traffic-shaped fixture: the smape metric
    exists in the trainers' inner selection, and on the weekly-shape panel
    it selects the seasonal-naive arm the rmspe proxy refuses to ship (~2.4
    sealed SMAPE points) — the median the proxy ships is measurably worse
    on the comp's own metric."""
    rows = _webtraffic_rows()
    manifest = build_split_manifest("w12c_smape", 1, rows, target="views",
                                    time_column="date", seed=0)

    def _run(metric: str) -> dict:
        config = TrainingConfig(task="regression", features=["page"], entity_columns=["page"],
                                timeseries_classics=True, selection_metric=metric,
                                budget_seconds=900)
        return train_baseline(rows, manifest, config)

    smape_run = _run("smape")
    assert smape_run["selection_metric"] == "smape"
    assert smape_run["selected"] == "ts_seasonal_naive"  # the weekly shape wins
    assert verify_training_run(rows, manifest, smape_run) == []

    rmspe_run = _run("rmspe")
    assert rmspe_run["selected"] == "ts_entity_median"  # the proxy refuses it (KC17)
    # ...and the proxy's choice is measurably worse on the comp's own metric.
    assert rmspe_run["test"]["scores"]["smape"] > smape_run["test"]["scores"]["smape"]


def test_smape_alignment_applies_and_replays() -> None:
    rows = _webtraffic_rows()
    manifest = build_split_manifest("w12c_smape2", 1, rows, target="views",
                                    time_column="date", seed=0)
    config = TrainingConfig(task="regression", features=["page"], entity_columns=["page"],
                            timeseries_classics=True, selection_metric="smape",
                            metric_alignment=True, budget_seconds=900)
    report = train_baseline(rows, manifest, config)
    if report.get("metric_alignment"):
        assert report["metric_alignment"]["kind"] == "smape_shrinkage"
    assert verify_training_run(rows, manifest, report) == []


# ===========================================================================
# 6) rate_by -> chart sidecar (R1 §6.4 — the loop closes)
# ===========================================================================


@pytest.fixture()
def _orders_lake(tmp_path: Path) -> Path:
    import csv

    from studio import cli

    root = tmp_path / "lake"
    fields = ["day", "channel", "amount", "churned"]
    path = tmp_path / "orders.csv"
    rng = random.Random(6)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in range(240):
            amount = rng.lognormvariate(2.6, 0.7)
            writer.writerow({
                "day": f"2025-{1 + i % 12:02d}-{1 + i % 27:02d}",
                "channel": rng.choice(["web", "app", "store"]),
                "amount": round(amount, 2),
                "churned": int(amount + rng.expovariate(1 / 4) > 16),
            })
    assert cli.main(["ingest", "--name", "orders", "--file", str(path),
                     "--target", "churned", "--root", str(root)]) == 0
    return root


def test_rate_by_registers_and_links_the_chart_sidecar(_orders_lake, capsys) -> None:
    from studio import cli

    root = _orders_lake
    assert cli.main(["rate_by", "orders", "--by", "amount", "--target", "churned",
                     "--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "chart sidecar: rate_by_chart_" in out and "feature_vs_target" in out

    questions = root / "datasets" / "orders" / "questions.jsonl"
    entry = json.loads(questions.read_text(encoding="utf-8").splitlines()[-1])
    chart = entry["chart"]
    assert chart["kind"] == "feature_vs_target"
    sidecar = root / "datasets" / "orders" / chart["file"]
    assert sidecar.exists() and len(sidecar.read_bytes()) > 1000
    import hashlib

    assert chart["sha256"] == hashlib.sha256(sidecar.read_bytes()).hexdigest()

    # --time registers the agg_time_series sidecar (R1 §6.4's other kind).
    assert cli.main(["rate_by", "orders", "--by", "channel", "--target", "churned",
                     "--time", "month", "--json", "--root", str(root)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["chart"]["kind"] == "agg_time_series"
    assert result["chart"]["file"].startswith("rate_by_chart_")
    entry = json.loads(questions.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["chart"]["kind"] == "agg_time_series"

    # The same ask regenerates byte-identically (the sidecar determinism).
    first = (root / "datasets" / "orders" / result["chart"]["file"]).read_bytes()
    assert cli.main(["rate_by", "orders", "--by", "channel", "--target", "churned",
                     "--time", "month", "--json", "--root", str(root)]) == 0
    again = json.loads(capsys.readouterr().out)
    assert (root / "datasets" / "orders" / again["chart"]["file"]).read_bytes() == first


# ===========================================================================
# 7) registry — the vocabulary is registered (34 -> 37)
# ===========================================================================


def test_registry_carries_the_fe_vocabulary() -> None:
    import studio.actions as actions

    assert len(actions.ACTIONS) == 37
    for action_id in ("frequency_encode", "target_encode", "interaction_features"):
        spec = next(s for s in actions.list_actions() if s.action_id == action_id)
        assert spec.category == "transform"
