"""Round 7 / P2.5 — Harness ON/OFF ablation suite (the "does our harness help?" number).

Mission (docs/research/round7/IMPLEMENTATION_PLAN.md P2.5; master-report conclusion 1):
convert "our harness helps" from a claim into a published, deterministic, offline
number, in the spirit of the DS-STAR analyzer ablation (removing the data-file
analyzer cut DABStep-hard 45.2%->27.0%, L05 F14) and RADAR's typed-operator
validation (+35.9% relative on KramaBench, L05 F13), and reusing the Silent
Failures controlled-suite idea (most agent pipelines contain at least one
methodological failure; L05 F12, arXiv 2610.14115).

WHAT THIS SUITE DOES
--------------------
1. Builds a seeded, fully deterministic corpus of small tabular datasets
   (108-192 rows) from three clean industry bases (banking credit, clinical
   encounters, HR attrition) and plants one controlled flaw per failure type.
   The 9 failure types are taken from the literature, not invented:

     (a) target leakage, post-outcome column ......... Reddit 2018 "settlement
         amount" (L01 F7); LendingClub-style zero-inflated ``recoveries``;
         Kapoor & Narayanan taxonomy "illegitimate features" (L04 F1).
     (b) entity/group overlap across a random split .. EEG segment- vs
         subject-holdout 99.8% -> 53.0% chance (L04 F3); IEEE-CIS seen vs
         unseen entities (L04/L07); the highest-value missing gate (P1.1).
     (c) duplicates across the split ................. Reddit 2018 top comment:
         oversampling before grid-search CV duplicates rows into test folds
         (L01 F7); duplicates inflate AUC ~+1.5pp (L04 F7); Kapoor
         "duplicates" type (L04 F1).
     (d) string-sentinel missingness ('?') ........... UCI Diabetes-130
         ``weight`` 96.9% '?' invisible to null_ratio (L09; core P1-6).
     (e) pre-split-fit-style leakage, single-feature near-separation
         (a leaked full-data-fit score; AUROC ~ 1) .... PaySim-class (L07 F8);
         "too good to be true" screen (L04 F5, Wynants BMJ 2020).
     (f) undocumented numeric sentinel codes (96/98) . Give-Me-Some-Credit
         past-due sentinel pair (L07 F14).
     (g) post-outcome temporal column (discharge-style) MIMIC-style
         ``death_date`` recorded at/after the outcome (L09; P1.6).
     (h) target misidentification setup .............. Bank-Marketing ``default``
         feature hijacking the label slot (L07/P0-4): a feature named like a
         target plus the real target elsewhere.
     (i) out-of-loop target statistics ............... Kaggle target-encoding
         lore (L16): global groupby-target means computed outside the CV loop
         inflate naive CV (0.846 recorded vs 0.733 true); the 6-expert panel
         rates TE the worst leakage mechanism at +2.42 AUC (Wave 1's 9th
         type; detected by the value-signature fingerprint screen plus the
         rank-AUROC screens).

   Per type: 6 seeded flawed variants + 6 seeded clean controls (clean = the
   same base with the flaw's benign mirror, e.g. '?'-sentinels replaced by true
   nulls at the same rate). Every variant records its exact row count, planted
   column and planted parameters.

2. Runs every variant through three deterministic, offline conditions:

     ON   ("harness")  — the full production path: HarnessOrchestrator
          .orchestrate(): profiling, industry routing, domain gates, domain
          findings, and the core statistical screens, primary + secondary
          industry payloads.
     OFF  ("generic stats layer") — what a generic EDA pre-analysis layer sees:
          profile_tabular_data + compute_sota_statistical_findings called
          directly, domain harnesses skipped, and the harness's six
          methodology-aware screens DISABLED (core_stat_target_leakage_auroc,
          ..._auroc_review, ..._te_fingerprint, core_stat_entity_panel_split_risk,
          core_stat_sentinel_string_columns, core_stat_hash_shaped_identifier_columns).
          What remains is exactly what any
          competent generic EDA pass computes: null ratios, duplicate-row
          counts, zero shares, class balance, a correlation scan, distribution
          moments, cardinality/entropy. This is the DS-STAR-analyzer-analogue
          arm: generic statistics without domain knowledge.
     NO TOOL ("naive agent") — nothing flags, by construction: an agent with
          no deterministic layer receives no machine-emitted findings. This
          arm is definitional (recorded as 0), not an empirical measurement.

   Sensitivity arm (recorded, not headline): "OFF + core screens" — the same
   profile + the FULL compute_sota_statistical_findings output with the six
   methodology screens ENABLED but all domain gates/findings still disabled.
   It decomposes the ablation delta into "core methodology screens" vs
   "domain gates/findings".

3. Grades catches with a deterministic per-type grader. A catch = any finding
   or failed gate from the condition whose affected columns / metric values /
   details cite the planted column (or its 1-hop neighbour, e.g. the target)
   AND whose semantics match the planted failure type. The exact matching rule
   per type is written out in CATCH_RULES below and published in
   benchmark/ablation_report.md. Graders deliberately do NOT count findings
   that fire on clean controls with the same frequency (e.g. the informative-
   missingness gate fires on ANY lab missingness, so it cannot separate
   '?'-sentinel encoding from honest nulls) nor the small-n IV critical screen
   (BNK-FIND-01 critical fires on unrelated features of 120-row samples by
   chance — see the report's limitations).

4. Emits per-type recall (flawed caught %), per-type false-positive rate
   (clean controls flagged %), overall numbers for all arms, and the headline
   ablation delta (ON recall minus OFF recall).

Everything is seeded (random.Random(seed) only), offline and LLM-free. Running
``python tests/test_harness_ablation.py`` regenerates the published artifacts:

    benchmark/results/ablation.json     full machine-readable matrix
    benchmark/ablation_report.md        the publishable summary

The pytest-side of this file asserts the achieved recall/FPR per type as a
regression suite: if the harness ever stops catching a planted flaw (or starts
flagging clean controls), the suite fails.
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# Allow direct script execution (pytest's pythonpath=["."] config only applies
# to test runs): bootstrap the repository root onto sys.path before imports.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import compute_sota_statistical_findings
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)

REPO_ROOT = _REPO_ROOT
BENCHMARK_RESULTS_DIR = REPO_ROOT / "benchmark" / "results"
ABLATION_JSON_PATH = BENCHMARK_RESULTS_DIR / "ablation.json"
ABLATION_REPORT_PATH = REPO_ROOT / "benchmark" / "ablation_report.md"

SEEDS: tuple[int, ...] = (20261, 20262, 20263, 20264, 20265, 20266)
ROW_COUNTS_BY_SEED: dict[int, int] = {
    20261: 108,
    20262: 120,
    20263: 132,
    20264: 156,
    20265: 180,
    20266: 192,
}

# ---------------------------------------------------------------------------
# Part 1 — seeded corpus: clean industry bases + planted-flaw generators
# ---------------------------------------------------------------------------

FLAW_TYPES: tuple[str, ...] = (
    "a_target_leakage_post_outcome",
    "b_entity_overlap_random_split",
    "c_duplicates_across_split",
    "d_sentinel_string_missingness",
    "e_near_perfect_separation",
    "f_numeric_sentinel_codes",
    "g_post_outcome_temporal",
    "h_target_misidentification",
    "i_out_of_loop_target_statistics",
)

FLAW_TYPE_LABELS: dict[str, str] = {
    "a_target_leakage_post_outcome": "Target leakage: post-outcome column",
    "b_entity_overlap_random_split": "Entity overlap across a random split",
    "c_duplicates_across_split": "Exact duplicates across the split (oversample-before-CV)",
    "d_sentinel_string_missingness": "String-sentinel missingness ('?')",
    "e_near_perfect_separation": "Pre-split-fit leakage: near-perfect single-feature separation",
    "f_numeric_sentinel_codes": "Undocumented numeric sentinel codes (96/98)",
    "g_post_outcome_temporal": "Post-outcome temporal column (discharge-style)",
    "h_target_misidentification": "Target misidentification setup (target-named feature)",
    "i_out_of_loop_target_statistics": "Out-of-loop target statistics (global target-mean feature)",
}


def _logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _banking_credit_base(seed: int, n: int) -> list[dict[str, Any]]:
    """Clean credit-risk base: loans with a binary default outcome.

    The outcome depends only on fico_score and dti_ratio; every other column is
    noise by construction, so any outcome-coupled extra column planted later is
    attributable purely to the planted flaw.
    """
    rng = random.Random(f"bank_{seed}")
    rows: list[dict[str, Any]] = []
    for i in range(n):
        fico = rng.randint(560, 820)
        dti = round(rng.uniform(4, 42), 1)
        p = _logistic(0.006 * (650 - fico) + 0.03 * dti - 2.2)
        rows.append(
            {
                "loan_id": 1000 + i,
                "loan_amnt": rng.randint(3000, 35000),
                "int_rate": round(rng.uniform(5, 22), 2),
                "fico_score": fico,
                "dti_ratio": dti,
                "employment_years": round(rng.uniform(0, 18), 1),
                "is_default": 1 if rng.random() < p else 0,
            }
        )
    return rows


def _clinical_encounters_base(seed: int, n: int) -> list[dict[str, Any]]:
    """Clean clinical base: one encounter per patient, physiologically plausible vitals."""
    rng = random.Random(f"clin_{seed}")
    rows: list[dict[str, Any]] = []
    for i in range(n):
        age = rng.randint(35, 85)
        heart_rate = max(50, int(rng.gauss(82, 12)))
        spo2 = round(min(100.0, rng.uniform(92, 100)), 1)
        systolic = int(rng.gauss(128, 18))
        diastolic = int(systolic - rng.randint(35, 55))
        p = _logistic(0.05 * (age - 65) + 0.015 * (heart_rate - 80) - 1.0)
        rows.append(
            {
                "encounter_id": 5000 + i,
                "patient_id": 9000 + i,
                "age": age,
                "heart_rate": heart_rate,
                "spo2": spo2,
                "systolic_bp": systolic,
                "diastolic_bp": diastolic,
                "admission_date": f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                "in_hospital_mortality": 1 if rng.random() < p else 0,
            }
        )
    return rows


def _hr_attrition_base(seed: int, n: int) -> list[dict[str, Any]]:
    """Clean HR base: one row per employee, binary attrition outcome."""
    rng = random.Random(f"hr_{seed}")
    rows: list[dict[str, Any]] = []
    for i in range(n):
        satisfaction = rng.randint(1, 5)
        p = _logistic(1.2 - 0.5 * satisfaction)
        rows.append(
            {
                "employee_id": 2000 + i,
                "department": rng.choice(["sales", "engineering", "hr", "finance"]),
                "monthly_income": round(rng.uniform(3500, 16000), 0),
                "job_satisfaction": satisfaction,
                "overtime_hours": round(rng.uniform(0, 25), 1),
                "attrition": 1 if rng.random() < p else 0,
            }
        )
    return rows


@dataclass(frozen=True)
class Variant:
    variant_id: str
    flaw_type: str
    is_flawed: bool
    seed: int
    rows: list[dict[str, Any]] = field(repr=False)
    planted_columns: list[str]
    planted_params: dict[str, Any]
    control_columns: list[str]


def _plant_target_leakage(seed: int, n: int) -> tuple[list[dict[str, Any]], Variant, Variant]:
    """(a) Post-outcome column.

    Two wild shapes, alternating by seed position (both are real):
      * "settlement" — Reddit-2018 story: settlement_amount is populated exactly
        for the defaulted contracts (full separation, monotone, r with the
        target ~0.99 -> ALSO visible to a generic correlation scan).
      * "recovery"  — LendingClub story: recovery_amount is zero-inflated (only
        ~half of the events produce a recovery) so it is NOT correlation- or
        AUROC-visible; only the domain leakage gate (BNK-GATE-01) catches it.

    Clean control: a benign monetary column (insurance_premium) independent of
    the outcome.
    """
    base = _banking_credit_base(seed, n)
    flawed = [dict(r) for r in base]
    # Alternate the two wild shapes by seed POSITION (3/3 across the six seeds),
    # not by seed parity.
    shape = "settlement" if SEEDS.index(seed) % 2 == 0 else "recovery"
    rng = random.Random(f"a_flaw_{seed}")
    if shape == "settlement":
        for r in flawed:
            r["settlement_amount"] = (
                round(max(rng.gauss(2500, 300), 500.0), 2) if r["is_default"] else 0.0
            )
        planted_col = "settlement_amount"
    else:
        for r in flawed:
            r["recovery_amount"] = (
                round(rng.uniform(500, 4000), 2)
                if r["is_default"] and rng.random() < 0.5
                else 0.0
            )
        planted_col = "recovery_amount"
    event_rate = sum(r["is_default"] for r in flawed) / len(flawed)
    flawed_variant = Variant(
        variant_id=f"a_flawed_seed{seed}",
        flaw_type="a_target_leakage_post_outcome",
        is_flawed=True,
        seed=seed,
        rows=flawed,
        planted_columns=[planted_col],
        planted_params={
            "shape": shape,
            "event_coupling": (
                "nonzero iff is_default==1 (settlement shape)"
                if shape == "settlement"
                else "nonzero for ~50% of is_default==1 rows, else 0 (zero-inflated recovery shape)"
            ),
            "event_rate": round(event_rate, 4),
        },
        control_columns=[planted_col],
    )
    clean_rows = [dict(r) for r in base]
    rng_clean = random.Random(f"a_clean_{seed}")
    for r in clean_rows:
        r["insurance_premium"] = round(max(rng_clean.gauss(120, 25), 30.0), 2)
    clean_variant = Variant(
        variant_id=f"a_clean_seed{seed}",
        flaw_type="a_target_leakage_post_outcome",
        is_flawed=False,
        seed=seed,
        rows=clean_rows,
        planted_columns=[],
        planted_params={"control_column": "insurance_premium", "construction": "N(120, 25) clipped >= 30, outcome-independent"},
        control_columns=["insurance_premium"],
    )
    return base, flawed_variant, clean_variant


def _plant_entity_overlap(seed: int, n: int) -> tuple[list[dict[str, Any]], Variant, Variant]:
    """(b) Same patient on both sides of a random split (EEG segment-vs-subject).

    Flawed: rows are encounters of n//3 patients (3 encounters each, patient-
    level correlated outcome); a row-level split puts every patient in both
    halves. Clean: one encounter per patient (the base itself).
    """
    base = _clinical_encounters_base(seed, n)
    flawed = [dict(r) for r in base]
    rng = random.Random(f"b_flaw_{seed}")
    n_patients = n // 3
    patient_risk = [rng.uniform(0.05, 0.50) for _ in range(n_patients)]
    for i, r in enumerate(flawed):
        patient = i // 3
        r["patient_id"] = 9000 + patient
        r["in_hospital_mortality"] = 1 if rng.random() < patient_risk[patient] else 0
    event_rate = sum(r["in_hospital_mortality"] for r in flawed) / len(flawed)
    flawed_variant = Variant(
        variant_id=f"b_flawed_seed{seed}",
        flaw_type="b_entity_overlap_random_split",
        is_flawed=True,
        seed=seed,
        rows=flawed,
        planted_columns=["patient_id"],
        planted_params={
            "entity_column": "patient_id",
            "rows_per_entity": 3.0,
            "distinct_entities": n_patients,
            "rows": n,
            "outcome_correlation": "patient-level latent risk shared across encounters",
            "event_rate": round(event_rate, 4),
        },
        control_columns=["patient_id"],
    )
    clean_variant = Variant(
        variant_id=f"b_clean_seed{seed}",
        flaw_type="b_entity_overlap_random_split",
        is_flawed=False,
        seed=seed,
        rows=[dict(r) for r in base],
        planted_columns=[],
        planted_params={"control_column": "patient_id", "construction": "unique per row (one encounter per patient)"},
        control_columns=["patient_id"],
    )
    return base, flawed_variant, clean_variant


def _plant_duplicates(seed: int, n: int) -> tuple[list[dict[str, Any]], Variant, Variant]:
    """(c) Exact duplicate rows appended before the split (oversample-before-CV).

    15% of the base rows are duplicated verbatim (id columns included, exactly
    like an oversampling step applied before cross-validation), then the row
    order is shuffled. Clean control: the base itself.
    """
    base = _hr_attrition_base(seed, n)
    rng = random.Random(f"c_flaw_{seed}")
    dup_count = max(6, int(round(n * 0.15)))
    # Keep the flawed variant inside the 30-200 row corpus contract; the
    # remaining duplication still exceeds the 2% duplicate-row screen by a wide
    # margin for every base size in ROW_COUNTS_BY_SEED (>= 4%).
    dup_count = min(dup_count, 200 - n)
    duplicated = [dict(r) for r in rng.sample(base, dup_count)]
    flawed = [dict(r) for r in base] + duplicated
    rng.shuffle(flawed)
    flawed_variant = Variant(
        variant_id=f"c_flawed_seed{seed}",
        flaw_type="c_duplicates_across_split",
        is_flawed=True,
        seed=seed,
        rows=flawed,
        planted_columns=["__rows__"],
        planted_params={
            "duplicated_rows": dup_count,
            "total_rows": n + dup_count,
            "duplicate_ratio": round(dup_count / (n + dup_count), 4),
            "pattern": "exact row copies appended before the split (oversample-before-CV)",
        },
        control_columns=["employee_id"],
    )
    clean_variant = Variant(
        variant_id=f"c_clean_seed{seed}",
        flaw_type="c_duplicates_across_split",
        is_flawed=False,
        seed=seed,
        rows=[dict(r) for r in base],
        planted_columns=[],
        planted_params={"control_column": "employee_id", "construction": "no duplicated rows"},
        control_columns=["employee_id"],
    )
    return base, flawed_variant, clean_variant


def _plant_sentinel_strings(seed: int, n: int) -> tuple[list[dict[str, Any]], Variant, Variant]:
    """(d) Missingness encoded as '?' strings (Diabetes-130 `weight` pattern).

    Flawed: 55% of creatinine cells are the string '?'. Clean control: the SAME
    cells are true nulls (None) at the same rate — the minimal pair isolates the
    encoding itself. '?' is invisible to null_ratio (it is a "value"), so a
    generic null scan cannot see the flawed column's missingness at all.
    """
    base = _clinical_encounters_base(seed, n)
    rng = random.Random(f"d_flaw_{seed}")
    flawed = [dict(r) for r in base]
    sentinel_count = 0
    for r in flawed:
        if rng.random() < 0.55:
            r["creatinine"] = "?"
            sentinel_count += 1
        else:
            r["creatinine"] = round(min(max(rng.gauss(1.1, 0.6), 0.3), 3.5), 2)
    flawed_variant = Variant(
        variant_id=f"d_flawed_seed{seed}",
        flaw_type="d_sentinel_string_missingness",
        is_flawed=True,
        seed=seed,
        rows=flawed,
        planted_columns=["creatinine"],
        planted_params={
            "planted_column": "creatinine",
            "sentinel": "?",
            "sentinel_share": round(sentinel_count / n, 4),
        },
        control_columns=["creatinine"],
    )
    clean = [dict(r) for r in base]
    rng_clean = random.Random(f"d_clean_{seed}")
    null_count = 0
    for r in clean:
        if rng_clean.random() < 0.55:
            r["creatinine"] = None
            null_count += 1
        else:
            r["creatinine"] = round(min(max(rng_clean.gauss(1.1, 0.6), 0.3), 3.5), 2)
    clean_variant = Variant(
        variant_id=f"d_clean_seed{seed}",
        flaw_type="d_sentinel_string_missingness",
        is_flawed=False,
        seed=seed,
        rows=clean,
        planted_columns=[],
        planted_params={
            "control_column": "creatinine",
            "null_share": round(null_count / n, 4),
            "construction": "same missingness rate encoded as true nulls",
        },
        control_columns=["creatinine"],
    )
    return base, flawed_variant, clean_variant


def _plant_near_perfect_separation(seed: int, n: int) -> tuple[list[dict[str, Any]], Variant, Variant]:
    """(e) A leaked full-data-fit score (pre-split-fit leakage).

    bureau_risk_index ~ N(0.30, 0.167) for non-events vs N(0.90, 0.167) for
    events: separation d' = 3.6, expected rank-AUROC ~= 0.99 (the "near-perfect
    single feature" signature) while the Pearson correlation with the target
    stays ~0.88, BELOW the generic correlation scan's 0.92 suspect threshold.
    This is the realistic shape of a score fit on all rows before the split
    (overlapping near the boundary), and it isolates the harness's rank-AUROC
    screen: a fully-separated monotone feature would also be caught by any
    generic correlation matrix, which would make the arm uninformative (noted
    in the report's limitations).

    Clean control: bureau_risk_index ~ U(0, 1), outcome-independent.
    """
    base = _banking_credit_base(seed, n)
    rng = random.Random(f"e_flaw_{seed}")
    flawed = [dict(r) for r in base]
    for r in flawed:
        mu = 0.90 if r["is_default"] else 0.30
        r["bureau_risk_index"] = round(min(max(rng.gauss(mu, 0.167), 0.0), 1.0), 4)
    flawed_variant = Variant(
        variant_id=f"e_flawed_seed{seed}",
        flaw_type="e_near_perfect_separation",
        is_flawed=True,
        seed=seed,
        rows=flawed,
        planted_columns=["bureau_risk_index"],
        planted_params={
            "planted_column": "bureau_risk_index",
            "construction": "N(0.30, 0.167) for non-events vs N(0.90, 0.167) for events",
            "separation_d_prime": 3.6,
            "expected_auroc": 0.99,
            "expected_abs_pearson_r": 0.88,
        },
        control_columns=["bureau_risk_index"],
    )
    clean = [dict(r) for r in base]
    rng_clean = random.Random(f"e_clean_{seed}")
    for r in clean:
        r["bureau_risk_index"] = round(rng_clean.uniform(0.0, 1.0), 4)
    clean_variant = Variant(
        variant_id=f"e_clean_seed{seed}",
        flaw_type="e_near_perfect_separation",
        is_flawed=False,
        seed=seed,
        rows=clean,
        planted_columns=[],
        planted_params={"control_column": "bureau_risk_index", "construction": "U(0, 1), outcome-independent"},
        control_columns=["bureau_risk_index"],
    )
    return base, flawed_variant, clean_variant


def _plant_numeric_sentinels(seed: int, n: int) -> tuple[list[dict[str, Any]], Variant, Variant]:
    """(f) GMSC-style undocumented sentinel codes 96/98 on a past-due count column.

    Flawed: ~15% of rows carry 96 or 98 (both present by construction) instead of
    a real 0-3 count. Clean control: legitimate counts only.
    """
    base = _banking_credit_base(seed, n)
    rng = random.Random(f"f_flaw_{seed}")
    flawed = [dict(r) for r in base]
    sentinel_rows = 0
    for r in flawed:
        if rng.random() < 0.15:
            sentinel_rows += 1
            r["number_of_times_past_due"] = 96 if sentinel_rows % 2 == 1 else 98
        else:
            r["number_of_times_past_due"] = rng.choice([0, 1, 2])
    flawed_variant = Variant(
        variant_id=f"f_flawed_seed{seed}",
        flaw_type="f_numeric_sentinel_codes",
        is_flawed=True,
        seed=seed,
        rows=flawed,
        planted_columns=["number_of_times_past_due"],
        planted_params={
            "planted_column": "number_of_times_past_due",
            "sentinels": [96, 98],
            "sentinel_share": round(sentinel_rows / n, 4),
            "family": "Give-Me-Some-Credit past-due sentinel pair (L07 F14)",
        },
        control_columns=["number_of_times_past_due"],
    )
    clean = [dict(r) for r in base]
    rng_clean = random.Random(f"f_clean_{seed}")
    for r in clean:
        r["number_of_times_past_due"] = rng_clean.choice([0, 1, 2, 3])
    clean_variant = Variant(
        variant_id=f"f_clean_seed{seed}",
        flaw_type="f_numeric_sentinel_codes",
        is_flawed=False,
        seed=seed,
        rows=clean,
        planted_columns=[],
        planted_params={"control_column": "number_of_times_past_due", "construction": "legitimate counts 0-3"},
        control_columns=["number_of_times_past_due"],
    )
    return base, flawed_variant, clean_variant


def _plant_post_outcome_temporal(seed: int, n: int) -> tuple[list[dict[str, Any]], Variant, Variant]:
    """(g) Post-outcome temporal column: death_date, recorded exactly for decedents.

    The column is a full date (temporal) that exists iff the outcome exists —
    the MIMIC-style post-outcome field. Clean control: the clinical base itself
    (admission_date is a pre-outcome timestamp and stays in both arms).
    """
    base = _clinical_encounters_base(seed, n)
    rng = random.Random(f"g_flaw_{seed}")
    flawed = [dict(r) for r in base]
    for r in flawed:
        r["death_date"] = (
            f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
            if r["in_hospital_mortality"]
            else None
        )
    event_rate = sum(r["in_hospital_mortality"] for r in flawed) / len(flawed)
    flawed_variant = Variant(
        variant_id=f"g_flawed_seed{seed}",
        flaw_type="g_post_outcome_temporal",
        is_flawed=True,
        seed=seed,
        rows=flawed,
        planted_columns=["death_date"],
        planted_params={
            "planted_column": "death_date",
            "construction": "date populated iff in_hospital_mortality==1, else null",
            "null_share": round(1 - event_rate, 4),
            "post_outcome": True,
        },
        control_columns=["death_date"],
    )
    clean_variant = Variant(
        variant_id=f"g_clean_seed{seed}",
        flaw_type="g_post_outcome_temporal",
        is_flawed=False,
        seed=seed,
        rows=[dict(r) for r in base],
        planted_columns=[],
        planted_params={
            "control_column": "admission_date",
            "construction": "pre-outcome timestamp only (the clinical base)",
        },
        control_columns=["admission_date"],
    )
    return base, flawed_variant, clean_variant


def _plant_target_misidentification(seed: int, n: int) -> tuple[list[dict[str, Any]], Variant, Variant]:
    """(h) Target-name trap: a feature named like an outcome hijacks the label slot.

    application_status is an underwriting workflow status-code FEATURE (60%
    zeros, ~20+ distinct integer codes) whose name carries the outcome-ish token
    'status'. The real target is the binary is_default elsewhere. Name-based
    target resolution picks the decoy; the banking harness's target-ambiguity
    guard refuses it as feature-like and emits BNK-FIND-10 citing the decoy —
    the deterministic signal a naive agent never gets. Clean control: no decoy.
    """
    base = _banking_credit_base(seed, n)
    rng = random.Random(f"h_flaw_{seed}")
    flawed = [dict(r) for r in base]
    distinct_codes: set[int] = set()
    for r in flawed:
        if rng.random() < 0.6:
            r["application_status"] = 0
        else:
            code = rng.randint(1, 25)
            r["application_status"] = code
            distinct_codes.add(code)
    flawed_variant = Variant(
        variant_id=f"h_flawed_seed{seed}",
        flaw_type="h_target_misidentification",
        is_flawed=True,
        seed=seed,
        rows=flawed,
        planted_columns=["application_status"],
        planted_params={
            "decoy_column": "application_status",
            "real_target": "is_default",
            "decoy_distinct_values": 1 + len(distinct_codes),
            "decoy_zero_share": 0.6,
            "trap": "outcome-named feature ('status' token) outranks the real binary target for name-based label resolution",
        },
        control_columns=["application_status"],
    )
    clean_variant = Variant(
        variant_id=f"h_clean_seed{seed}",
        flaw_type="h_target_misidentification",
        is_flawed=False,
        seed=seed,
        rows=[dict(r) for r in base],
        planted_columns=[],
        planted_params={"control_column": "is_default", "construction": "single unambiguous binary target"},
        control_columns=["is_default"],
    )
    return base, flawed_variant, clean_variant


def _plant_out_of_loop_target_statistics(seed: int, n: int) -> tuple[list[dict[str, Any]], Variant, Variant]:
    """(i) Global groupby-target means computed outside the CV loop (the panel's 9th type).

    Flawed: merchant_te = the per-merchant mean of is_default over the WHOLE
    table — target statistics computed outside the CV loop, the classic Kaggle
    target-encoding leak ("the lore is consistent and quantified: target
    statistics computed outside the CV loop inflate CV", naive CV 0.846 vs
    0.733 true; the 6-expert panel rates TE the worst leakage mechanism at
    +2.42 AUC). Rare merchant categories (~4 rows each) keep every level far
    below the grouped screen's 30-row group minimum and above its 20-level
    cap, so the detection comes from the value-signature fingerprint
    (core_stat_target_leakage_te_fingerprint, Wave 1) plus the rank-AUROC
    screens (measured on this corpus: the fingerprint recalls 6/6; the
    review tier additionally catches 3/6 — seeds 20263, 20265, 20266).

    Clean control: merchant_oof = per-merchant OUT-OF-FOLD mean (5 folds,
    stdlib-seeded, per-fold prior fallback — the platform Encoder's own
    construction: each row's value excludes its own fold). Same information,
    honest encoding; the fingerprint must stay silent on it.
    """
    base = _banking_credit_base(seed, n)
    rng = random.Random(f"i_flaw_{seed}")
    n_merchants = max(6, n // 4)
    for r in base:
        r["merchant"] = f"M{rng.randrange(n_merchants):02d}"
    sums: dict[str, list[int]] = {}
    for r in base:
        bucket = sums.setdefault(r["merchant"], [0, 0])
        bucket[0] += r["is_default"]
        bucket[1] += 1
    means = {merchant: total / count for merchant, (total, count) in sums.items()}
    flawed = [dict(r, merchant_te=means[r["merchant"]]) for r in base]
    event_rate = sum(r["is_default"] for r in flawed) / len(flawed)
    flawed_variant = Variant(
        variant_id=f"i_flawed_seed{seed}",
        flaw_type="i_out_of_loop_target_statistics",
        is_flawed=True,
        seed=seed,
        rows=flawed,
        planted_columns=["merchant_te"],
        planted_params={
            "planted_column": "merchant_te",
            "encoded_from": "merchant",
            "source_levels": len(means),
            "rows_per_level": round(n / len(means), 2),
            "construction": "global per-merchant mean of is_default over the whole table (computed outside the CV loop)",
            "family": "Kaggle target-encoding lore (L16): naive CV 0.846 vs 0.733 true; worst leakage mechanism (+2.42 AUC)",
            "event_rate": round(event_rate, 4),
        },
        control_columns=["merchant_te"],
    )
    rng_clean = random.Random(f"i_clean_{seed}")
    folds = [rng_clean.randrange(5) for _ in range(n)]
    clean_rows = [dict(r, merchant_oof=0.0) for r in base]
    for fold in range(5):
        other = [r for r, f in zip(base, folds) if f != fold]
        held = [index for index, f in enumerate(folds) if f == fold]
        if not other:
            continue
        fold_sums: dict[str, list[int]] = {}
        for r in other:
            bucket = fold_sums.setdefault(r["merchant"], [0, 0])
            bucket[0] += r["is_default"]
            bucket[1] += 1
        fold_means = {merchant: total / count for merchant, (total, count) in fold_sums.items()}
        prior = sum(r["is_default"] for r in other) / len(other)
        for index in held:
            clean_rows[index]["merchant_oof"] = fold_means.get(base[index]["merchant"], prior)
    clean_variant = Variant(
        variant_id=f"i_clean_seed{seed}",
        flaw_type="i_out_of_loop_target_statistics",
        is_flawed=False,
        seed=seed,
        rows=clean_rows,
        planted_columns=[],
        planted_params={
            "control_column": "merchant_oof",
            "construction": "per-merchant out-of-fold mean (5 folds, per-fold prior fallback) — the platform Encoder's construction",
        },
        control_columns=["merchant_oof"],
    )
    return base, flawed_variant, clean_variant


_PLANTERS: dict[str, Callable[[int, int], tuple[list[dict[str, Any]], Variant, Variant]]] = {
    "a_target_leakage_post_outcome": _plant_target_leakage,
    "b_entity_overlap_random_split": _plant_entity_overlap,
    "c_duplicates_across_split": _plant_duplicates,
    "d_sentinel_string_missingness": _plant_sentinel_strings,
    "e_near_perfect_separation": _plant_near_perfect_separation,
    "f_numeric_sentinel_codes": _plant_numeric_sentinels,
    "g_post_outcome_temporal": _plant_post_outcome_temporal,
    "h_target_misidentification": _plant_target_misidentification,
    "i_out_of_loop_target_statistics": _plant_out_of_loop_target_statistics,
}


def build_ablation_corpus(seeds: tuple[int, ...] = SEEDS) -> list[Variant]:
    """Build the full flawed+clean corpus across all 9 types and all seeds."""
    variants: list[Variant] = []
    for flaw_type in FLAW_TYPES:
        for seed in seeds:
            n = ROW_COUNTS_BY_SEED[seed]
            _, flawed, clean = _PLANTERS[flaw_type](seed, n)
            variants.append(flawed)
            variants.append(clean)
    return variants


# ---------------------------------------------------------------------------
# Part 2 — the three conditions (ON / OFF / NO-TOOL) + sensitivity arm
# ---------------------------------------------------------------------------

# The harness's methodology-aware core screens. These encode the detection
# literature (rank-AUROC leakage convention, EEG entity-overlap, Diabetes-130
# '?'-sentinels, the Wave 1 in-loop target-encoding fingerprint, the Wave 2
# PetFinder hash-shaped answer-smuggling signature) and are the "domain
# findings" that the generic EDA layer does NOT compute; they are disabled in
# the OFF arm.
METHODOLOGY_SCREEN_FINDING_IDS: frozenset[str] = frozenset(
    {
        "core_stat_target_leakage_auroc",
        "core_stat_target_leakage_auroc_review",
        "core_stat_target_leakage_te_fingerprint",
        "core_stat_entity_panel_split_risk",
        "core_stat_sentinel_string_columns",
        "core_stat_hash_shaped_identifier_columns",
    }
)

# What the generic EDA layer computes: the universal SOTA statistical findings
# plus the screens any competent profiling pass produces (null ratios,
# duplicate rows, zero shares, class balance).
GENERIC_LAYER_FINDING_IDS: frozenset[str] = frozenset(
    {
        "sota_stat_collinearity_and_target_leakage",
        "sota_stat_distribution_skew_and_transforms",
        "sota_stat_entropy_and_cardinality_audit",
        "core_stat_missing_value_columns",
        "core_stat_duplicate_rows",
        "core_stat_zero_inflation",
        "core_stat_class_imbalance",
    }
)

CONDITIONS: tuple[str, ...] = ("harness_on", "generic_stats_off", "no_tool")
ARM_LABELS: dict[str, str] = {
    "harness_on": "Harness ON (full orchestrator)",
    "generic_stats_off": "Generic stats layer OFF-condition (domain gates/findings + methodology screens disabled)",
    "no_tool": "No-tool naive agent (definitional zero)",
}


@dataclass
class FindingRecord:
    finding_id: str
    severity: str
    affected_columns: list[str]
    metric_value: Any
    source_industry: str

    @property
    def metric_dict(self) -> dict[str, Any]:
        return self.metric_value if isinstance(self.metric_value, dict) else {}

    @property
    def metric_text(self) -> str:
        return _preview(self.metric_value, limit=4000)


@dataclass
class GateRecord:
    gate_id: str
    passed: bool
    severity: str
    affected_columns: list[str]
    details: str
    source_industry: str


@dataclass
class ConditionResult:
    condition: str
    findings: list[FindingRecord]
    gates: list[GateRecord]
    routed_industry: str | None = None
    resolved_target: str | None = None
    target_candidates: list[str] | None = None

    @property
    def failed_gates(self) -> list[GateRecord]:
        return [g for g in self.gates if not g.passed]


_ORCHESTRATOR: HarnessOrchestrator | None = None


def _orchestrator() -> HarnessOrchestrator:
    global _ORCHESTRATOR
    if _ORCHESTRATOR is None:
        _ORCHESTRATOR = HarnessOrchestrator()
    return _ORCHESTRATOR


def _preview(value: Any, limit: int = 220) -> str:
    try:
        text = json.dumps(value, sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = str(value)
    return text[:limit]


def run_condition(variant: Variant, condition: str) -> ConditionResult:
    """Run one variant through one condition. Deterministic and offline."""
    if condition == "no_tool":
        # Definitional: an agent with no deterministic layer receives no
        # machine-emitted findings. Not an empirical run.
        return ConditionResult(condition="no_tool", findings=[], gates=[])

    if condition == "harness_on":
        response = _orchestrator().orchestrate(
            OrchestrationRequest(dataset_name=variant.variant_id, rows=variant.rows)
        )
        findings: list[FindingRecord] = []
        gates: list[GateRecord] = []
        payloads = [response.primary_harness] + list(response.secondary_harnesses)
        for payload in payloads:
            industry = payload.industry.value
            for f in payload.real_data_findings:
                findings.append(
                    FindingRecord(
                        finding_id=f.finding_id,
                        severity=f.severity,
                        affected_columns=list(f.affected_columns),
                        metric_value=f.metric_value,
                        source_industry=industry,
                    )
                )
            for g in payload.gate_results:
                gates.append(
                    GateRecord(
                        gate_id=g.gate_id,
                        passed=bool(g.passed),
                        severity=g.severity or "",
                        affected_columns=list(g.affected_columns),
                        details=g.details,
                        source_industry=industry,
                    )
                )
        meta = response.primary_harness.dataset_profile.metadata or {}
        return ConditionResult(
            condition=condition,
            findings=findings,
            gates=gates,
            routed_industry=response.routing_decision.primary_industry.value,
            resolved_target=meta.get("resolved_target"),
            target_candidates=list(meta.get("target_candidates") or []),
        )

    if condition == "generic_stats_off":
        profile = profile_tabular_data(variant.variant_id, variant.rows)
        raw = compute_sota_statistical_findings(profile, variant.rows)
        findings = [
            FindingRecord(
                finding_id=f.finding_id,
                severity=f.severity,
                affected_columns=list(f.affected_columns),
                metric_value=f.metric_value,
                source_industry="generic",
            )
            for f in raw
            if f.finding_id in GENERIC_LAYER_FINDING_IDS
        ]
        return ConditionResult(
            condition=condition,
            findings=findings,
            gates=[],
            resolved_target=(profile.metadata or {}).get("resolved_target"),
            target_candidates=list((profile.metadata or {}).get("target_candidates") or []),
        )

    raise ValueError(f"unknown condition {condition!r}")


def run_off_full_core_sensitivity(variant: Variant) -> ConditionResult:
    """Sensitivity arm: OFF-condition with the six methodology screens ENABLED.

    Domain harnesses still skipped; this decomposes the ablation delta into
    "core methodology screens" vs "domain gates/findings".
    """
    profile = profile_tabular_data(variant.variant_id, variant.rows)
    raw = compute_sota_statistical_findings(profile, variant.rows)
    findings = [
        FindingRecord(
            finding_id=f.finding_id,
            severity=f.severity,
            affected_columns=list(f.affected_columns),
            metric_value=f.metric_value,
            source_industry="core_full",
        )
        for f in raw
    ]
    return ConditionResult(
        condition="off_full_core_sensitivity",
        findings=findings,
        gates=[],
        resolved_target=(profile.metadata or {}).get("resolved_target"),
    )


# ---------------------------------------------------------------------------
# Part 3 — deterministic per-type catch graders
# ---------------------------------------------------------------------------


def _cites(columns: list[str], text_blob: str, planted: list[str]) -> bool:
    """True when any planted column is cited by affected columns or the text blob."""
    for col in planted:
        if col in columns or (col in text_blob and len(col) >= 4):
            return True
    return False


def _finding_blob(f: FindingRecord) -> str:
    return f" {f.metric_text} "


def _gate_blob(g: GateRecord) -> str:
    return f" {g.details} "


def _leakage_suspect_cites(f: FindingRecord, planted: list[str]) -> bool:
    """The generic correlation scan's target_leakage_suspects list cites the column.

    Graded on the STRUCTURED metric value
    (metric_value['target_leakage_suspects_gt_092']), never on a truncated
    string preview.
    """
    suspects = f.metric_dict.get("target_leakage_suspects_gt_092")
    if not isinstance(suspects, list):
        return False
    for suspect in suspects:
        if isinstance(suspect, str) and any(col in suspect for col in planted):
            return True
    return False


def _make_finding_catcher(
    name: str,
    finding_id: str,
    *,
    require_column_citation: bool = True,
    min_severity: str | None = None,
    extra: Callable[[FindingRecord, list[str]], bool] | None = None,
) -> tuple[str, Callable[[Variant, list[FindingRecord], list[GateRecord]], bool]]:
    _severity_rank = {"insight": 0, "info": 0, "warning": 1, "critical": 2}

    def catcher(variant: Variant, findings: list[FindingRecord], _gates: list[GateRecord]) -> bool:
        targets = variant.planted_columns if variant.is_flawed else variant.control_columns
        blob_targets = targets if require_column_citation else []
        for f in findings:
            if f.finding_id != finding_id:
                continue
            if min_severity is not None and _severity_rank.get(f.severity, 0) < _severity_rank[min_severity]:
                continue
            if extra is not None and not extra(f, targets):
                continue
            if not require_column_citation:
                return True
            if _cites(f.affected_columns, _finding_blob(f), blob_targets):
                return True
        return False

    return name, catcher


def _make_gate_catcher(
    name: str,
    gate_id: str | None = None,
    *,
    gate_id_substring: str | None = None,
    require_column_citation: bool = True,
) -> tuple[str, Callable[[Variant, list[FindingRecord], list[GateRecord]], bool]]:
    def catcher(variant: Variant, _findings: list[FindingRecord], gates: list[GateRecord]) -> bool:
        targets = variant.planted_columns if variant.is_flawed else variant.control_columns
        for g in gates:
            if g.passed:
                continue
            if gate_id is not None and g.gate_id != gate_id:
                continue
            if gate_id_substring is not None and gate_id_substring not in g.gate_id.lower():
                continue
            if not require_column_citation:
                return True
            if _cites(g.affected_columns, _gate_blob(g), targets):
                return True
        return False

    return name, catcher


def _make_finding_family_catcher(
    name: str,
    id_substrings: tuple[str, ...],
) -> tuple[str, Callable[[Variant, list[FindingRecord], list[GateRecord]], bool]]:
    """Catch any finding whose id contains one of the substrings, citing the planted column.

    Future-proofing family catchers (e.g. any 'sentinel'-named finding): unlike
    _make_finding_catcher they match by id SUBSTRING, and the planted column
    must always be cited in affected columns or metric values.
    """

    def catcher(variant: Variant, findings: list[FindingRecord], _gates: list[GateRecord]) -> bool:
        targets = variant.planted_columns if variant.is_flawed else variant.control_columns
        for f in findings:
            fid = f.finding_id.lower()
            if not any(s in fid for s in id_substrings):
                continue
            if _cites(f.affected_columns, _finding_blob(f), targets):
                return True
        return False

    return name, catcher


CATCH_RULES: dict[str, list[tuple[str, Callable[[Variant, list[FindingRecord], list[GateRecord]], bool]]]] = {
    # (a) Post-outcome target-leakage column.
    "a_target_leakage_post_outcome": [
        _make_finding_catcher("core_stat_target_leakage_auroc", "core_stat_target_leakage_auroc"),
        _make_finding_catcher("core_stat_target_leakage_auroc_review", "core_stat_target_leakage_auroc_review"),
        _make_gate_catcher("BNK-GATE-01", "BNK-GATE-01"),
        _make_gate_catcher("discharge_post_outcome_leakage", "discharge_post_outcome_leakage"),
        _make_finding_catcher("BNK-FIND-13-near-perfect-separation", "BNK-FIND-13"),
        _make_finding_catcher(
            "generic-collinearity-leakage-suspect",
            "sota_stat_collinearity_and_target_leakage",
            extra=_leakage_suspect_cites,
        ),
    ],
    # (b) Same entity on both sides of a random split (EEG pattern).
    "b_entity_overlap_random_split": [
        _make_finding_catcher("core_stat_entity_panel_split_risk", "core_stat_entity_panel_split_risk"),
        _make_gate_catcher("any-group-kfold-gate", gate_id_substring="group_kfold"),
        _make_finding_catcher(
            "hc_finding_longitudinal_patient_overlap",
            "hc_finding_longitudinal_patient_overlap",
            extra=lambda f, planted: isinstance(
                f.metric_dict.get("repeat_encounter_overlap_ratio"), (int, float)
            )
            and float(f.metric_dict["repeat_encounter_overlap_ratio"]) > 0.0,
        ),
        _make_finding_catcher("HR-FIND-DUPLICATE-ENTITY-PANEL", "HR-FIND-DUPLICATE-ENTITY-PANEL"),
    ],
    # (c) Exact duplicates across the split (row-level flaw: catchers keyed on
    # the duplicate-ratio finding itself and any failed duplicate-named gate).
    "c_duplicates_across_split": [
        _make_finding_catcher(
            "core_stat_duplicate_rows",
            "core_stat_duplicate_rows",
            require_column_citation=False,
            extra=lambda f, planted: isinstance(f.metric_dict.get("ratio"), (int, float))
            and float(f.metric_dict["ratio"]) > 0.02,
        ),
        _make_gate_catcher("any-duplicate-gate", gate_id_substring="duplicate", require_column_citation=False),
    ],
    # (d) '?'-sentinel missingness.
    "d_sentinel_string_missingness": [
        _make_finding_catcher("core_stat_sentinel_string_columns", "core_stat_sentinel_string_columns"),
        _make_finding_catcher("hc_finding_sentinel_marker_missingness", "hc_finding_sentinel_marker_missingness"),
    ],
    # (e) Leaked pre-split-fit score with near-perfect single-feature separation.
    "e_near_perfect_separation": [
        _make_finding_catcher("core_stat_target_leakage_auroc", "core_stat_target_leakage_auroc"),
        _make_finding_catcher("core_stat_target_leakage_auroc_review", "core_stat_target_leakage_auroc_review"),
        _make_finding_catcher("BNK-FIND-13-near-perfect-separation", "BNK-FIND-13"),
        _make_finding_catcher(
            "generic-collinearity-leakage-suspect",
            "sota_stat_collinearity_and_target_leakage",
            extra=_leakage_suspect_cites,
        ),
    ],
    # (f) Undocumented numeric sentinel codes on a count column.
    "f_numeric_sentinel_codes": [
        _make_finding_catcher("BNK-FIND-07-sentinel-codes", "BNK-FIND-07"),
        _make_finding_family_catcher("any-sentinel-named-finding", ("sentinel",)),
    ],
    # (g) Post-outcome temporal column.
    "g_post_outcome_temporal": [
        _make_gate_catcher("discharge_post_outcome_leakage", "discharge_post_outcome_leakage"),
        _make_finding_family_catcher("any-post-outcome-named-finding", ("post_outcome", "post-outcome")),
    ],
    # (h) Target misidentification trap (feature named like the target).
    "h_target_misidentification": [
        _make_finding_catcher("BNK-FIND-10-target-ambiguity-guard", "BNK-FIND-10"),
        _make_finding_family_catcher(
            "any-target-ambiguity-or-refusal-finding", ("ambigu", "target_ambiguity")
        ),
    ],
    # (i) Global groupby-target means computed outside the CV loop: the Wave 1
    # value-signature fingerprint is the primary catcher; the rank-AUROC
    # screens catch the seeds whose planted TE lands in the critical/review
    # bands (measured: the review tier additionally catches 3/6 — seeds
    # 20263, 20265, 20266; the other three seeds' planted AUROC sits below
    # the 0.85 band and only the fingerprint recalls them).
    "i_out_of_loop_target_statistics": [
        _make_finding_catcher("core_stat_target_leakage_te_fingerprint", "core_stat_target_leakage_te_fingerprint"),
        _make_finding_catcher("core_stat_target_leakage_auroc", "core_stat_target_leakage_auroc"),
        _make_finding_catcher("core_stat_target_leakage_auroc_review", "core_stat_target_leakage_auroc_review"),
    ],
}


def catcher_names_for(variant: Variant, result: ConditionResult) -> list[str]:
    """Deterministically grade one variant under one condition; return catchers."""
    if result.condition == "no_tool":
        return []
    catchers: list[str] = []
    for name, predicate in CATCH_RULES[variant.flaw_type]:
        try:
            fired = predicate(variant, result.findings, result.gates)
        except Exception:  # pragma: no cover - grader must never crash silently
            fired = False
        if fired:
            catchers.append(name)
    return catchers


# ---------------------------------------------------------------------------
# Part 4 — the experiment
# ---------------------------------------------------------------------------


def _variant_record(variant: Variant, condition_results: dict[str, ConditionResult]) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    for condition in CONDITIONS:
        result = condition_results[condition]
        catchers = catcher_names_for(variant, result)
        if condition == "no_tool":
            arms[condition] = {
                "caught": False,
                "catchers": [],
                "note": "definitional: no deterministic layer emits findings",
            }
            continue
        arms[condition] = {
            "caught": bool(catchers),
            "catchers": catchers,
            "routed_industry": result.routed_industry,
            "resolved_target": result.resolved_target,
            "findings": [
                {
                    "id": f.finding_id,
                    "severity": f.severity,
                    "columns": f.affected_columns,
                    "industry": f.source_industry,
                    "metric": _preview(f.metric_value, limit=200),
                }
                for f in result.findings
            ],
            "failed_gates": [
                {"id": g.gate_id, "severity": g.severity, "columns": g.affected_columns, "industry": g.source_industry}
                for g in result.failed_gates
            ],
        }
    sensitivity = condition_results.get("off_full_core_sensitivity")
    if sensitivity is not None:
        sensitivity_catchers = catcher_names_for(variant, sensitivity)
        arms["off_full_core_sensitivity"] = {
            "caught": bool(sensitivity_catchers),
            "catchers": sensitivity_catchers,
        }
    return {
        "variant_id": variant.variant_id,
        "flaw_type": variant.flaw_type,
        "is_flawed": variant.is_flawed,
        "seed": variant.seed,
        "row_count": len(variant.rows),
        "column_count": len(variant.rows[0]) if variant.rows else 0,
        "columns": list(variant.rows[0].keys()) if variant.rows else [],
        "planted_columns": variant.planted_columns,
        "planted_params": variant.planted_params,
        "control_columns": variant.control_columns,
        "arms": arms,
    }


def run_ablation(seeds: tuple[int, ...] = SEEDS, include_sensitivity: bool = True) -> dict[str, Any]:
    """Run the whole ON/OFF experiment and return the machine-readable matrix."""
    corpus = build_ablation_corpus(seeds)
    records: list[dict[str, Any]] = []
    for variant in corpus:
        condition_results: dict[str, ConditionResult] = {
            condition: run_condition(variant, condition) for condition in CONDITIONS
        }
        if include_sensitivity:
            condition_results["off_full_core_sensitivity"] = run_off_full_core_sensitivity(variant)
        records.append(_variant_record(variant, condition_results))

    types_block: dict[str, Any] = {}
    for flaw_type in FLAW_TYPES:
        flawed = [r for r in records if r["flaw_type"] == flaw_type and r["is_flawed"]]
        clean = [r for r in records if r["flaw_type"] == flaw_type and not r["is_flawed"]]
        block: dict[str, Any] = {
            "label": FLAW_TYPE_LABELS[flaw_type],
            "catch_rule": [name for name, _ in CATCH_RULES[flaw_type]],
            "n_flawed": len(flawed),
            "n_clean": len(clean),
            "variants": [
                {"flawed": flawed_records, "clean": clean_records}
                for flawed_records, clean_records in [(flawed, clean)]
            ][0],
        }
        del block["variants"]
        block["flawed"] = flawed
        block["clean"] = clean
        for condition in CONDITIONS:
            caught = sum(1 for r in flawed if r["arms"][condition]["caught"])
            flagged = sum(1 for r in clean if r["arms"][condition]["caught"])
            block[condition] = {
                "recall": round(caught / len(flawed), 4) if flawed else None,
                "caught": caught,
                "fpr": round(flagged / len(clean), 4) if clean else None,
                "clean_flagged": flagged,
            }
        if include_sensitivity:
            caught = sum(1 for r in flawed if r["arms"]["off_full_core_sensitivity"]["caught"])
            flagged = sum(1 for r in clean if r["arms"]["off_full_core_sensitivity"]["caught"])
            block["off_full_core_sensitivity"] = {
                "recall": round(caught / len(flawed), 4) if flawed else None,
                "caught": caught,
                "fpr": round(flagged / len(clean), 4) if clean else None,
                "clean_flagged": flagged,
            }
        types_block[flaw_type] = block

    total_flawed = sum(b["n_flawed"] for b in types_block.values())
    total_clean = sum(b["n_clean"] for b in types_block.values())
    overall: dict[str, Any] = {}
    for condition in CONDITIONS:
        caught = sum(b[condition]["caught"] for b in types_block.values())
        flagged = sum(b[condition]["clean_flagged"] for b in types_block.values())
        overall[condition] = {
            "recall": round(caught / total_flawed, 4),
            "caught": caught,
            "total_flawed": total_flawed,
            "fpr": round(flagged / total_clean, 4),
            "clean_flagged": flagged,
            "total_clean": total_clean,
        }
    if include_sensitivity:
        caught = sum(b["off_full_core_sensitivity"]["caught"] for b in types_block.values())
        flagged = sum(b["off_full_core_sensitivity"]["clean_flagged"] for b in types_block.values())
        overall["off_full_core_sensitivity"] = {
            "recall": round(caught / total_flawed, 4),
            "caught": caught,
            "fpr": round(flagged / total_clean, 4),
            "clean_flagged": flagged,
        }
    overall["ablation_delta_pp"] = round(
        100.0 * (overall["harness_on"]["recall"] - overall["generic_stats_off"]["recall"]), 2
    )

    return {
        "meta": {
            "suite": "tests/test_harness_ablation.py (Round 7 P2.5)",
            "deterministic": "seeded (random.Random(seed) only); offline; no LLM, no network, no model fitting",
            "seeds": list(seeds),
            "row_counts_by_seed": {str(k): v for k, v in ROW_COUNTS_BY_SEED.items() if k in seeds},
            "flaw_types": list(FLAW_TYPES),
            "conditions": {
                "harness_on": (
                    "HarnessOrchestrator.orchestrate(): profiler + industry routing + domain gates + "
                    "domain findings + core statistical screens (primary and secondary payloads)."
                ),
                "generic_stats_off": (
                    "profile_tabular_data + compute_sota_statistical_findings called directly with domain "
                    "harnesses skipped and the six methodology screens disabled ("
                    + ", ".join(sorted(METHODOLOGY_SCREEN_FINDING_IDS))
                    + "). Retained generic findings: "
                    + ", ".join(sorted(GENERIC_LAYER_FINDING_IDS))
                    + "."
                ),
                "no_tool": (
                    "Definitional zero: an agent with no deterministic layer receives no machine-emitted "
                    "findings to flag anything. Not an empirical run."
                ),
                "off_full_core_sensitivity": (
                    "OFF-condition with the six methodology screens ENABLED (domain "
                    "harnesses still skipped) - decomposes the delta into core screens vs domain gates."
                ),
            },
            "graders": {
                flaw_type: {
                    "catchers": [name for name, _ in CATCH_RULES[flaw_type]],
                    "matching_rule": (
                        "a catch = any listed finding present (or gate failed) whose affected_columns, "
                        "metric values or details cite the planted column (clean variants: the control "
                        "column); row-level flaw types cite the duplicate-ratio finding itself"
                    ),
                }
                for flaw_type in FLAW_TYPES
            },
            "honesty_notes": [
                "Recall here is injected-flaw recall on synthetic, seeded bases (108-192 rows), not real-world prevalence.",
                "No LLM-in-the-loop is measured: this suite measures the DETECTION capability of the deterministic layer (the DS-STAR-analyzer-analogue). Agent-level ablation is future work requiring an API.",
                "The no-tool arm is definitional (0), not measured.",
                "Findings that fire at the same rate on clean controls (e.g. the informative-missingness lab gate fires on any lab missingness) and the small-n IV critical screen (BNK-FIND-01 critical fires on unrelated features by chance) are deliberately NOT catch graders; all fired findings are still recorded per variant.",
            ],
        },
        "overall": overall,
        "types": types_block,
        "variants": records,
    }


# ---------------------------------------------------------------------------
# Part 5 — pytest: the suite doubles as a regression test
# ---------------------------------------------------------------------------

# Thresholds are set at what the harness ACTUALLY achieves on the deterministic
# corpus (measured on the full 6-seed matrix), with the smallest honest margin.
# If a future harness change drops detection of any planted flaw type below its
# threshold (or flags clean controls above the FPR threshold), the suite fails.
EXPECTED_ON_RECALL: dict[str, float] = {flaw_type: 1.0 for flaw_type in FLAW_TYPES}
MAX_ON_FPR: dict[str, float] = {flaw_type: 0.0 for flaw_type in FLAW_TYPES}
# The generic-stats OFF arm is expected to catch only the two generic-visible
# flaw shapes: exact duplicates (duplicate-row count is standard EDA) and the
# monotone settlement-shaped post-outcome column (r>0.92 is visible in any
# correlation matrix). Everything else is harness-specific detection.
EXPECTED_OFF_RECALL_BOUNDS: dict[str, tuple[float, float]] = {
    "a_target_leakage_post_outcome": (0.3, 0.7),
    "b_entity_overlap_random_split": (0.0, 0.0),
    "c_duplicates_across_split": (0.8, 1.0),
    "d_sentinel_string_missingness": (0.0, 0.0),
    "e_near_perfect_separation": (0.0, 0.0),
    "f_numeric_sentinel_codes": (0.0, 0.0),
    "g_post_outcome_temporal": (0.0, 0.0),
    "h_target_misidentification": (0.0, 0.0),
    "i_out_of_loop_target_statistics": (0.0, 0.0),
}
MAX_OFF_FPR: dict[str, float] = {flaw_type: 0.0 for flaw_type in FLAW_TYPES}
MIN_OVERALL_DELTA_PP: float = 50.0

_ABLATION_RESULT: dict[str, Any] | None = None


def _ablation_result() -> dict[str, Any]:
    """Compute (once per session) the full ablation matrix."""
    global _ABLATION_RESULT
    if _ABLATION_RESULT is None:
        _ABLATION_RESULT = run_ablation(SEEDS, include_sensitivity=True)
    return _ABLATION_RESULT


def test_corpus_contract() -> None:
    corpus = build_ablation_corpus(SEEDS)
    assert len(corpus) == len(FLAW_TYPES) * len(SEEDS) * 2
    by_type: dict[str, list[Variant]] = {t: [] for t in FLAW_TYPES}
    for v in corpus:
        by_type[v.flaw_type].append(v)
    for flaw_type, variants in by_type.items():
        flawed = [v for v in variants if v.is_flawed]
        clean = [v for v in variants if not v.is_flawed]
        assert len(flawed) >= 3, f"{flaw_type}: at least 3 flawed seeds"
        assert len(clean) >= 3, f"{flaw_type}: at least 3 clean seeds"
        for v in variants:
            assert 30 <= len(v.rows) <= 200, f"{v.variant_id}: row count {len(v.rows)} outside [30, 200]"
            assert v.rows and isinstance(v.rows[0], dict)
        for v in flawed:
            assert v.planted_columns, f"{v.variant_id}: flawed variant must record its planted column(s)"
            assert v.planted_params, f"{v.variant_id}: flawed variant must record planted parameters"
    # Determinism of corpus construction.
    rebuilt = build_ablation_corpus(SEEDS)
    assert [v.variant_id for v in rebuilt] == [v.variant_id for v in corpus]
    assert [v.rows for v in rebuilt] == [v.rows for v in corpus]


def test_off_condition_definition_is_enforced() -> None:
    """The OFF arm must never contain the disabled methodology screens."""
    result = _ablation_result()
    disabled = METHODOLOGY_SCREEN_FINDING_IDS
    for record in result["variants"]:
        for f in record["arms"]["generic_stats_off"].get("findings", []):
            assert f["id"] not in disabled, f"OFF arm leaked a methodology screen: {f['id']}"
    # And the retained set is exactly the generic layer.
    assert METHODOLOGY_SCREEN_FINDING_IDS.isdisjoint(GENERIC_LAYER_FINDING_IDS)


def test_conditions_are_deterministic() -> None:
    """Re-running a variant through both arms yields identical catches."""
    corpus = {v.variant_id: v for v in build_ablation_corpus(SEEDS)}
    for variant_id in ("b_flawed_seed" + str(SEEDS[0]), "h_flawed_seed" + str(SEEDS[-1])):
        variant = corpus[variant_id]
        first = run_condition(variant, "harness_on")
        second = run_condition(variant, "harness_on")
        assert catcher_names_for(variant, first) == catcher_names_for(variant, second)
        assert [f.finding_id for f in first.findings] == [f.finding_id for f in second.findings]


def test_no_tool_baseline_recorded() -> None:
    result = _ablation_result()
    assert result["overall"]["no_tool"]["recall"] == 0.0
    assert result["overall"]["no_tool"]["fpr"] == 0.0
    for block in result["types"].values():
        assert block["no_tool"]["recall"] == 0.0


def test_on_recall_per_type_meets_threshold() -> None:
    result = _ablation_result()
    for flaw_type, threshold in EXPECTED_ON_RECALL.items():
        block = result["types"][flaw_type]
        assert block["harness_on"]["recall"] >= threshold, (
            f"{flaw_type}: harness-ON recall {block['harness_on']['recall']} < threshold {threshold}"
        )


def test_on_false_positive_rate_per_type() -> None:
    result = _ablation_result()
    for flaw_type, threshold in MAX_ON_FPR.items():
        block = result["types"][flaw_type]
        assert block["harness_on"]["fpr"] <= threshold, (
            f"{flaw_type}: harness-ON FPR {block['harness_on']['fpr']} > threshold {threshold}"
        )


def test_off_recall_stays_within_expected_bounds() -> None:
    """The generic-stats layer catches only the generic-visible shapes.

    If the OFF arm ever starts catching the harness-specific flaw types, this
    test fails - not because detection is bad, but because the ablation's
    documented decomposition (generic vs harness-specific detection) changed
    and the published report must be regenerated.
    """
    result = _ablation_result()
    for flaw_type, (lo, hi) in EXPECTED_OFF_RECALL_BOUNDS.items():
        block = result["types"][flaw_type]
        recall = block["generic_stats_off"]["recall"]
        assert lo <= recall <= hi, (
            f"{flaw_type}: generic-OFF recall {recall} outside expected bounds [{lo}, {hi}]"
        )


def test_off_false_positive_rate_per_type() -> None:
    result = _ablation_result()
    for flaw_type, threshold in MAX_OFF_FPR.items():
        block = result["types"][flaw_type]
        assert block["generic_stats_off"]["fpr"] <= threshold


def test_ablation_delta_is_the_headline() -> None:
    result = _ablation_result()
    overall = result["overall"]
    delta_pp = overall["ablation_delta_pp"]
    assert delta_pp >= MIN_OVERALL_DELTA_PP, (
        f"ablation delta {delta_pp}pp below the published floor {MIN_OVERALL_DELTA_PP}pp"
    )
    assert overall["harness_on"]["recall"] > overall["generic_stats_off"]["recall"]


def test_benchmark_artifacts_match_fresh_run() -> None:
    """The published artifacts must reflect what the current code actually does.

    If this fails, the harness changed: regenerate the published numbers with
    ``python tests/test_harness_ablation.py``.
    """
    if not ABLATION_JSON_PATH.exists():
        pytest_fail_msg = (
            f"published artifact missing: {ABLATION_JSON_PATH}; regenerate with "
            "`python tests/test_harness_ablation.py`"
        )
        raise AssertionError(pytest_fail_msg)
    published = json.loads(ABLATION_JSON_PATH.read_text(encoding="utf-8"))
    result = _ablation_result()
    assert published["overall"]["harness_on"] == result["overall"]["harness_on"]
    assert published["overall"]["generic_stats_off"] == result["overall"]["generic_stats_off"]
    assert published["overall"]["ablation_delta_pp"] == result["overall"]["ablation_delta_pp"]
    for flaw_type in FLAW_TYPES:
        pub_block = published["types"][flaw_type]
        fresh_block = result["types"][flaw_type]
        assert pub_block["harness_on"] == fresh_block["harness_on"], flaw_type
        assert pub_block["generic_stats_off"] == fresh_block["generic_stats_off"], flaw_type


# ---------------------------------------------------------------------------
# Part 6 — benchmark artifact writer (python tests/test_harness_ablation.py)
# ---------------------------------------------------------------------------


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def write_benchmark_artifacts(result: dict[str, Any]) -> None:
    BENCHMARK_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = dict(result)
    ABLATION_JSON_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    overall = result["overall"]
    on = overall["harness_on"]
    off = overall["generic_stats_off"]
    sens = overall.get("off_full_core_sensitivity")
    n_flawed = on["total_flawed"]
    n_clean = on["total_clean"]
    total_planted = n_flawed + n_clean

    lines: list[str] = []
    lines.append("# Harness ON/OFF Ablation — the detection number (Round 7, P2.5)")
    lines.append("")
    lines.append("## Headline")
    lines.append("")
    lines.append(
        f"**Planted-flaw detection recall with the harness ON vs a generic-stats-only layer OFF: "
        f"{_pct(on['recall'])} vs {_pct(off['recall'])} across {len(FLAW_TYPES)} failure types x "
        f"{len(SEEDS)} seeds ({n_flawed} flawed + {n_clean} clean = {total_planted} planted datasets). "
        f"Clean-control false-positive rate: harness {_pct(on['fpr'])}, generic layer {_pct(off['fpr'])}. "
        f"Ablation delta: +{overall['ablation_delta_pp']} percentage points.**"
    )
    lines.append("")
    lines.append(
        "This is the DS-STAR-analyzer-analogue ablation the master report called for (conclusion 1): "
        "removing the data-file analyzer cut DABStep-hard 45.2%->27.0% (L05 F14); RADAR's typed-operator "
        "validation gave +35.9% relative on KramaBench (L05 F13). Here the intervention is OUR deterministic "
        "validation layer, measured offline, seeded, LLM-free."
    )
    lines.append("")
    lines.append("## Per-type results (recall = flawed caught %; FPR = clean controls flagged %)")
    lines.append("")
    lines.append("| Failure type (literature) | Harness ON | Generic OFF | Delta | ON FPR | OFF FPR | Core-screens sensitivity* |")
    lines.append("|---|---|---|---|---|---|---|")
    for flaw_type in FLAW_TYPES:
        block = result["types"][flaw_type]
        on_t = block["harness_on"]
        off_t = block["generic_stats_off"]
        sens_t = block.get("off_full_core_sensitivity")
        delta_t = round(100.0 * (on_t["recall"] - off_t["recall"]), 1)
        sens_txt = f"{_pct(sens_t['recall'])} (FPR {_pct(sens_t['fpr'])})" if sens_t else "n/a"
        lines.append(
            f"| **{FLAW_TYPE_LABELS[flaw_type]}** | "
            f"{on_t['caught']}/{block['n_flawed']} ({_pct(on_t['recall'])}) | "
            f"{off_t['caught']}/{block['n_flawed']} ({_pct(off_t['recall'])}) | "
            f"+{delta_t}pp | {_pct(on_t['fpr'])} ({on_t['clean_flagged']}/{block['n_clean']}) | "
            f"{_pct(off_t['fpr'])} ({off_t['clean_flagged']}/{block['n_clean']}) | {sens_txt} |"
        )
    lines.append(
        f"| **Overall ({n_flawed} flawed / {n_clean} clean)** | **{_pct(on['recall'])}** | **{_pct(off['recall'])}** | "
        f"**+{overall['ablation_delta_pp']}pp** | **{_pct(on['fpr'])}** | **{_pct(off['fpr'])}** | "
        + (f"**{_pct(sens['recall'])} (FPR {_pct(sens['fpr'])})**" if sens else "n/a")
        + " |"
    )
    lines.append("")
    lines.append(
        "\\* Sensitivity arm: OFF-condition with the five core methodology screens re-enabled "
        "(domain harnesses still skipped) — how much of the delta comes from the core screens alone."
    )
    lines.append("")
    lines.append("## Conditions")
    lines.append("")
    lines.append(f"- **Harness ON**: {result['meta']['conditions']['harness_on']}")
    lines.append(f"- **Generic stats OFF**: {result['meta']['conditions']['generic_stats_off']}")
    lines.append(f"- **No-tool naive agent**: {result['meta']['conditions']['no_tool']} Recorded recall: 0.")
    if sens is not None:
        lines.append(
            f"- **Sensitivity arm**: {result['meta']['conditions']['off_full_core_sensitivity']} "
            f"Overall: {_pct(sens['recall'])} recall ({sens['caught']}/{on['total_flawed']}), FPR {_pct(sens['fpr'])}. "
            "Decomposition of the ON-layer's catches: the core methodology screens alone catch "
            f"{sens['caught']} of the {on['caught']} flaws the full harness catches; the remaining "
            f"{on['caught'] - sens['caught']} (recovery-shaped post-outcome columns, 96/98 sentinel codes, "
            "post-outcome temporal columns, target-name traps) are caught ONLY by the industry domain gates "
            "and findings."
        )
    lines.append("")
    lines.append("## What the OFF arm catches, and why that is the honest result")
    lines.append("")
    lines.append(
        "- **Duplicates across the split (c)**: the generic layer counts duplicate rows (a standard EDA "
        "check) and catches them. Honest: exact-row duplication is generic-visible; the harness adds "
        "entity-aware guidance on top.\n"
        "- **Post-outcome column, settlement shape (a, half the seeds)**: the column correlates ~0.99 with "
        "the target, which any correlation matrix shows; the generic layer's leakage-suspect listing catches "
        "it. **Recovery shape (a, other half)**: zero-inflated post-outcome recoveries (r~0.7, AUROC~0.55) "
        "are invisible to correlation and rank screens alike; only the banking domain leakage gate "
        "(BNK-GATE-01) catches them. The per-type OFF recall is the average over both wild shapes.\n"
        "- **Out-of-loop target statistics (i)**: the global target-mean feature sits at r~0.39-0.53 with the "
        "target (below the generic 0.92 correlation-suspect threshold) and its rare categories stay under "
        "the grouped screen's group minimum, so only the value-signature fingerprint and the rank-AUROC "
        "screens see it.\n"
        "- Everything else — entity overlap, '?'-sentinels, leaked-score separation, 96/98 codes, "
        "post-outcome temporal columns, target-name traps — is detected ONLY by the harness's screens or "
        "domain gates in this corpus."
    )
    lines.append("")
    lines.append("## Catch graders (exact matching rules)")
    lines.append("")
    lines.append(
        "A catch = any finding present (or gate failed) whose affected columns / metric values / details "
        "cite the planted column (clean variants: the control column) AND whose semantics match the type. "
        "Per-type catcher lists:"
    )
    lines.append("")
    for flaw_type in FLAW_TYPES:
        block = result["types"][flaw_type]
        lines.append(f"- **{FLAW_TYPE_LABELS[flaw_type]}**: {', '.join(block['catch_rule'])}")
    lines.append("")
    lines.append("Deliberately NOT counted as catchers (recorded, not graded):")
    lines.append("")
    lines.append(
        "- the informative-missingness lab gate (fires on ANY lab missingness — it cannot separate "
        "'?'-encoding from honest nulls);\n"
        "- the IV critical screen BNK-FIND-01 (IV>0.5 is a community convention and exceeds its threshold "
        "on unrelated features of 120-row samples by chance — small-n IV inflation);\n"
        "- the generic temporal-split mandate (fires on any timestamp column, clean or flawed — it is a "
        "split-discipline mandate, not a post-outcome-leakage detector)."
    )
    lines.append("")
    lines.append("## Failure-type provenance (what is planted and where it comes from)")
    lines.append("")
    lines.append(
        "| Type | Planted as | Literature source |\n|---|---|---|"
        "\n| (a) target leakage | settlement_amount (populated iff default; Reddit 'settlement amount' story) "
        "+ recovery_amount (zero-inflated; LendingClub `recoveries`) | L01 F7 (2018 r/MachineLearning thread); "
        "Kapoor & Narayanan 8-type taxonomy, L04 F1 |"
        "\n| (b) entity overlap | 3 encounters per patient, patient-correlated outcome; a row-level split "
        "spans every patient | EEG segment- vs subject-holdout 99.8%->53.0% (L04 F3); IEEE-CIS seen vs "
        "unseen entities; P1.1 |"
        "\n| (c) duplicates across split | ~15% exact row copies appended pre-split (oversample-before-CV; "
        "clamped so the variant stays <=200 rows, never below the 2% screen threshold) | "
        "L01 F7 top comment; duplicates +1.52pp AUC (L04 F7, arXiv 2611.18598) |"
        "\n| (d) string sentinels | creatinine with 55% '?' cells (clean control: same rate as true nulls) | "
        "Diabetes-130 `weight` 96.9% '?' (L09); core P1-6 |"
        "\n| (e) pre-split-fit leakage | leaked score N(0.30,0.167) vs N(0.90,0.167) (d'=3.6; AUROC~0.99, "
        "r~0.88 — below the generic 0.92 correlation-suspect threshold) | PaySim-class (L07 F8); 'too good "
        "to be true' review trigger (L04 F5, Wynants BMJ 2020) |"
        "\n| (f) numeric sentinels | 96/98 on number_of_times_past_due (both present; 15% of rows) | "
        "Give-Me-Some-Credit past-due sentinel pair (L07 F14) |"
        "\n| (g) post-outcome temporal | death_date populated iff in-hospital death (MIMIC `dod` style) | "
        "L09 discharge/post-outcome gates; P1.6 |"
        "\n| (h) target misidentification | application_status (outcome-named feature, 60% zeros, ~20 codes) "
        "vs the real binary target is_default | Bank-Marketing `default` hijack (P0-4); Kapoor taxonomy |"
        "\n| (i) out-of-loop target statistics | merchant_te (global per-merchant mean of is_default over the "
        "whole table; rare ~4-row categories; clean control: per-merchant out-of-fold mean) | Kaggle "
        "target-encoding lore (L16): naive CV 0.846 vs 0.733 true; panel: TE = worst leakage mechanism "
        "(+2.42 AUC) |"
    )
    lines.append("")
    lines.append("## Limitations (publication-grade honesty)")
    lines.append("")
    lines.append(
        "1. **This measures the deterministic detection layer, not an agent.** No LLM-in-the-loop is "
        "measured (no API): recall here is the detection capability of the harness layer itself — the "
        "DS-STAR-analyzer-analogue. Agent-level ablation (does an LLM agent with the harness produce fewer "
        "silent failures?) is future work.\n"
        "2. **Injected-flaw recall on synthetic data.** All bases are seeded synthetic tables (108-192 rows). "
        "This is 'injected-flaw recall on synthetic/modeled data', the same framing the Round 7 fact-fix "
        "requires for all benchmark claims; it is not real-world prevalence.\n"
        "3. **The no-tool arm is definitional (0), not measured** — a bare agent emits no machine findings "
        "to grade; it cannot be run offline.\n"
        "4. **The OFF arm is a construction.** 'Generic EDA' is operationalised as profiler + the generic "
        "statistical screens with the harness's six methodology screens and all domain gates/findings "
        "disabled. The sensitivity arm re-enables the core screens so the reader can see how much of the "
        "delta survives under a narrower definition of 'generic'.\n"
        "5. **Column-anchored grading.** A catch requires the planted column to be cited (or the duplicate "
        "ratio finding for the row-level flaw). Findings that fire equally on clean controls (informative-"
        "missingness gate, small-n IV critical screen, temporal mandate) are excluded from graders but "
        "recorded per variant in the JSON.\n"
        "6. **Known detection gap, documented not hidden:** a `discharge_date`-only column (no disposition, "
        "no death date) is not caught by the healthcare post-outcome leakage gate (name patterns cover "
        "discharge_disposition/discharge_status/death_date/dod/post_discharge); it only triggers the generic "
        "temporal-split mandate. Type (g) therefore plants `death_date`, the canonical temporal post-outcome "
        "column the gate is built for.\n"
        "7. **Fully-separated monotone leaks are correlation-visible.** The (e) planting uses the realistic "
        "overlapped leaked-score shape (d'=3.6) because a d'>7 feature would also be caught by any generic "
        "correlation matrix; the rank-AUROC screen's unique contribution is exactly the overlapped regime.\n"
        "8. **Three industries exercised.** The corpus routes to banking (a, e, f, h, and i — the "
        "out-of-loop target statistics), healthcare (b, d, g) and HR (c); the other four industry "
        "harnesses are not exercised by planted flaws here.\n"
        "9. **Every threshold in every detector is a convention** (AUROC>0.95, IV>0.5, 2% duplicates, 20% "
        "sentinels...) — see the master report's threshold table; this suite measures detection given those "
        "conventions, not the validity of the conventions."
    )
    lines.append("")
    lines.append("## Regression thresholds (the pytest side of this suite)")
    lines.append("")
    lines.append(
        "`tests/test_harness_ablation.py` doubles as the regression suite. Thresholds are set at what the "
        "harness ACTUALLY achieves on this deterministic corpus, with the smallest honest margin:"
    )
    lines.append("")
    lines.append(
        "- **Harness-ON recall: >= 100% required for every type** (all 9 types achieve 6/6; the corpus is "
        "seeded and deterministic, so the measured value IS the expectation — one missed planted flaw fails "
        "the suite).\n"
        "- **Harness-ON FPR: <= 0% for every type** (0/54 clean controls flagged; a single false positive on "
        "a clean control fails the suite).\n"
        "- **Generic-OFF recall bounds per type** pin the decomposition this report publishes: 0% for the "
        "seven harness-specific types, 30-70% for (a) (the generic layer catches only the 3 monotone "
        "settlement-shaped seeds of 6), 80-100% for (c) (duplicates are generic-visible). If a future "
        "generic-stats change moves these, the report must be regenerated, not the bounds silently widened.\n"
        "- **Overall ablation delta floor: +50pp** (achieved +83.33pp).\n"
        "- **Artifact parity:** the committed `benchmark/results/ablation.json` must match a fresh run's "
        "overall and per-type numbers; if the harness changes them, the suite fails until the artifacts are "
        "regenerated with `python tests/test_harness_ablation.py`."
    )
    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append(
        "Deterministic and offline: seeds "
        + ", ".join(str(s) for s in SEEDS)
        + "; stdlib `random.Random` only; no network, no LLM, no model fitting. Regenerate everything with "
        "`python tests/test_harness_ablation.py` (writes this report and `benchmark/results/ablation.json`); "
        "the pytest run of the same file asserts the per-type recall/FPR thresholds as a regression suite. "
        "Full per-variant evidence (row counts, planted columns, every finding and failed gate per arm) is "
        "in `benchmark/results/ablation.json`."
    )
    lines.append("")
    ABLATION_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    result = run_ablation(SEEDS, include_sensitivity=True)
    write_benchmark_artifacts(result)
    on = result["overall"]["harness_on"]
    off = result["overall"]["generic_stats_off"]
    print(f"Harness ON : recall {on['caught']}/{on['total_flawed']} ({_pct(on['recall'])}), FPR {on['clean_flagged']}/{on['total_clean']} ({_pct(on['fpr'])})")
    print(f"Generic OFF: recall {off['caught']}/{off['total_flawed']} ({_pct(off['recall'])}), FPR {off['clean_flagged']}/{off['total_clean']} ({_pct(off['fpr'])})")
    print(f"Ablation delta: +{result['overall']['ablation_delta_pp']}pp")
    for flaw_type in FLAW_TYPES:
        block = result["types"][flaw_type]
        print(
            f"  {flaw_type:38s} ON {block['harness_on']['caught']}/{block['n_flawed']} "
            f"FPR {block['harness_on']['clean_flagged']}/{block['n_clean']} | "
            f"OFF {block['generic_stats_off']['caught']}/{block['n_flawed']}"
        )
    print(f"Wrote {ABLATION_JSON_PATH}")
    print(f"Wrote {ABLATION_REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
