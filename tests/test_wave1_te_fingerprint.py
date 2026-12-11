"""Wave 1 ML-eval batch: the in-loop target-encoding fingerprint screen (Item 2).

Evidence anchors, in the neighbouring screens' citation style:
- Kaggle target-encoding lore (L16): target statistics computed OUTSIDE the CV
  loop inflate naive CV — 0.846 recorded vs 0.733 true — and the 6-expert panel
  rates target encoding the worst leakage mechanism at +2.42 AUC.
- The detection keys on the VALUE SIGNATURE (feature constant within each
  source level and equal to that level's label mean on the screened partition),
  never on column names: a `_te` suffix proves nothing either way.
- Studio's own Encoder (entity-grouped out-of-fold, smoothed) does not carry
  the signature by construction and must stay silent — the platform's correct
  encodings are the screen's regression discipline, mirroring the Wave 0
  test_review_tier_stays_silent_on_platform_oof_target_encoding.
"""

from __future__ import annotations

import random
import math
from typing import Any

import pytest

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import (
    compute_sota_statistical_findings,
    detect_in_loop_target_encodings,
)


def _findings_by_id(profile, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {f.finding_id: f for f in compute_sota_statistical_findings(profile, rows)}


def _credit_rows_with_merchant(seed: int = 31, n: int = 160, per_merchant: int = 4) -> list[dict[str, Any]]:
    """Banking-style base whose outcome depends only on fico/dti; merchant is pure noise.

    Rare categories by construction (~per_merchant rows per merchant), the regime
    the grouped AUROC screen structurally cannot see (its groups need 30 rows)
    and exactly where the in-loop fingerprint matters most.
    """
    rng = random.Random(f"te_probe_{seed}")
    rows: list[dict[str, Any]] = []
    for index in range(n):
        fico = rng.randint(560, 820)
        dti = round(rng.uniform(4, 42), 1)
        p = 1.0 / (1.0 + math.exp(-(0.006 * (650 - fico) + 0.03 * dti - 2.2)))
        rows.append({"fico_score": fico, "dti_ratio": dti,
                     "merchant": f"M{rng.randrange(max(6, n // per_merchant)):02d}",
                     "is_default": int(rng.random() < p)})
    return rows


def _plant_global_te(rows: list[dict[str, Any]], source: str = "merchant",
                     target: str = "is_default", column: str = "merchant_te",
                     decimals: int | None = None) -> list[dict[str, Any]]:
    """Global per-category label means over the whole table (the in-loop encoding)."""
    sums: dict[str, list[int]] = {}
    for row in rows:
        bucket = sums.setdefault(row[source], [0, 0])
        bucket[0] += row[target]
        bucket[1] += 1
    means = {level: total / count for level, (total, count) in sums.items()}
    planted = [dict(row) for row in rows]
    for row in planted:
        value = means[row[source]]
        row[column] = round(value, decimals) if decimals is not None else value
    return planted


def _plant_oof_te(rows: list[dict[str, Any]], source: str = "merchant",
                  target: str = "is_default", column: str = "merchant_oof",
                  folds: int = 5, seed: int = 0) -> list[dict[str, Any]]:
    """Per-category OUT-OF-FOLD means (each row's value excludes its own fold)."""
    rng = random.Random(f"oof_probe_{seed}")
    fold_of = [rng.randrange(folds) for _ in rows]
    planted = [dict(row) for row in rows]
    for fold in range(folds):
        other = [row for row, f in zip(rows, fold_of) if f != fold]
        held = [i for i, f in enumerate(fold_of) if f == fold]
        if not other:
            continue
        sums: dict[str, list[int]] = {}
        for row in other:
            bucket = sums.setdefault(row[source], [0, 0])
            bucket[0] += row[target]
            bucket[1] += 1
        means = {level: total / count for level, (total, count) in sums.items()}
        prior = sum(row[target] for row in other) / len(other)
        for i in held:
            planted[i][column] = means.get(rows[i][source], prior)
    return planted


# ---------------------------------------------------------------------------
# The fingerprint fires on the value signature — whatever the column is called
# ---------------------------------------------------------------------------

def test_fingerprint_fires_on_planted_global_te_with_rare_categories() -> None:
    rows = _plant_global_te(_credit_rows_with_merchant())
    profile = profile_tabular_data("te_planted_probe", rows, metadata={"target_column": "is_default"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_target_leakage_te_fingerprint"]
    assert finding.severity == "critical"
    record = finding.metric_value["top_offender"]
    assert record["feature"] == "merchant_te"
    assert record["encoded_from"] == "merchant"
    assert record["target"] == "is_default"
    assert record["match_share"] == 1.0
    assert record["source_levels"] > 10  # rare categories: many levels, ~4 rows each
    assert finding.metric_value["screen_basis"].startswith("value signature")
    assert "merchant_te" in finding.recommended_action
    assert "out-of-fold" in finding.recommended_action
    assert set(finding.affected_columns) >= {"merchant_te", "merchant", "is_default"}


def test_fingerprint_is_name_blind_and_suffix_blind() -> None:
    """The signature, not the name, is the trigger — both directions."""
    # (1) An innocently named column carrying the encoding still fires.
    rows = _plant_global_te(_credit_rows_with_merchant(), column="risk_adjustment_factor")
    profile = profile_tabular_data("te_innocent_name_probe", rows, metadata={"target_column": "is_default"})
    findings = _findings_by_id(profile, rows)
    record = findings["core_stat_target_leakage_te_fingerprint"].metric_value["top_offender"]
    assert record["feature"] == "risk_adjustment_factor"
    # (2) A `_te`-suffixed column of pure noise stays silent.
    rng = random.Random("suffix_noise")
    noisy = [dict(row, merchant_te=round(rng.uniform(0, 1), 6)) for row in _credit_rows_with_merchant()]
    profile = profile_tabular_data("te_suffix_noise_probe", noisy, metadata={"target_column": "is_default"})
    findings = _findings_by_id(profile, noisy)
    assert "core_stat_target_leakage_te_fingerprint" not in findings


def test_fingerprint_tolerates_rounded_encodings() -> None:
    """Real encoders round; 4-decimal means stay inside the 1e-4 tolerance."""
    rows = _plant_global_te(_credit_rows_with_merchant(), decimals=4)
    profile = profile_tabular_data("te_rounded_probe", rows, metadata={"target_column": "is_default"})
    findings = _findings_by_id(profile, rows)
    record = findings["core_stat_target_leakage_te_fingerprint"].metric_value["top_offender"]
    assert record["feature"] == "merchant_te"
    assert record["match_share"] == 1.0


def test_fingerprint_detection_is_deterministic_and_sorted() -> None:
    rows = _plant_global_te(_credit_rows_with_merchant())
    profile = profile_tabular_data("te_determinism_probe", rows, metadata={"target_column": "is_default"})
    first = detect_in_loop_target_encodings(profile, rows)
    second = detect_in_loop_target_encodings(profile, rows)
    assert first == second
    assert first == sorted(first, key=lambda rec: (-rec["match_share"], rec["feature"], rec["encoded_from"]))


# ---------------------------------------------------------------------------
# The platform's own out-of-fold encodings stay SILENT (FP discipline)
# ---------------------------------------------------------------------------

def test_fingerprint_stays_silent_on_out_of_fold_encoding() -> None:
    """The honest mirror: the same per-category means, encoded out-of-fold."""
    base = _credit_rows_with_merchant()
    rows = _plant_oof_te(base)
    profile = profile_tabular_data("te_oof_probe", rows, metadata={"target_column": "is_default"})
    findings = _findings_by_id(profile, rows)
    assert "core_stat_target_leakage_te_fingerprint" not in findings
    assert detect_in_loop_target_encodings(profile, rows) == []


def test_fingerprint_stays_silent_on_platform_encoder_output() -> None:
    """Regression: studio's Encoder (entity-grouped OOF, smooth='auto') produces
    the SAME information as a column and must never be flagged."""
    pd = pytest.importorskip("pandas")
    from studio import Encoder

    rows = _credit_rows_with_merchant(seed=47, n=400, per_merchant=8)
    frame = pd.DataFrame(rows)
    encoded = Encoder(target="is_default").fit_transform(frame)
    records = encoded.to_dict("records")
    profile = profile_tabular_data("te_encoder_probe", records, metadata={"target_column": "is_default"})
    findings = _findings_by_id(profile, records)
    assert "core_stat_target_leakage_te_fingerprint" not in findings
    assert detect_in_loop_target_encodings(profile, records) == []


def test_fingerprint_stays_silent_on_noise_controls() -> None:
    """Clean in-distribution data produces no fingerprint finding (0% FPR)."""
    rows = _credit_rows_with_merchant()
    profile = profile_tabular_data("te_clean_probe", rows, metadata={"target_column": "is_default"})
    findings = _findings_by_id(profile, rows)
    assert "core_stat_target_leakage_te_fingerprint" not in findings


# ---------------------------------------------------------------------------
# Coexistence: the existing screens keep their catches next to the new one
# ---------------------------------------------------------------------------

def test_type_e_planted_leak_still_fires_the_auroc_screen() -> None:
    """The ablation type (e) shape (leaked score, d'=3.6) still trips the critical
    rank-AUROC screen — the fingerprint must not displace existing detection."""
    rng = random.Random("type_e_probe")
    rows = []
    for index in range(120):
        mu = 0.90 if index % 4 == 0 else 0.30
        rows.append({"bureau_risk_index": round(min(max(rng.gauss(mu, 0.167), 0.0), 1.0), 4),
                     "noise": rng.uniform(0, 1), "is_default": int(index % 4 == 0)})
    profile = profile_tabular_data("type_e_probe", rows, metadata={"target_column": "is_default"})
    findings = _findings_by_id(profile, rows)
    critical = findings["core_stat_target_leakage_auroc"]
    assert "bureau_risk_index" in critical.metric_value["top_offender"]["feature"]
    # and the fingerprint does not fire on it (no categorical source matches).
    assert "core_stat_target_leakage_te_fingerprint" not in findings
