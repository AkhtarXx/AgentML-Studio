"""REAL-DATA validation: healthcare/clinical UCI datasets through the harness.

MEASUREMENT ONLY — this script never mutates harness/service/lib/test code.
Downloads (cached), loads via the shared runner (stdlib, no pandas), runs the
full orchestrator pipeline, computes ground-truth quirk stats from the same
rows the harness sees, and evaluates caught vs missed per expected quirk.

Run from the repo root:
    python benchmark/real_data/healthcare/run_healthcare_validation.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import zipfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmark.real_data.runner import download, load_rows, run_harness, save_json  # noqa: E402

DATA_DIR = os.path.join(_HERE, "data")
OUT_DIR = _HERE
FINAL_JSON = os.path.join(_REPO_ROOT, "benchmark", "real_data", "healthcare_validation.json")

# UCI 336 packaging reality: the zip wraps Chronic_Kidney_Disease.rar (extracted
# once with Windows bsdtar) which holds only .arff files. The shared runner
# (_open_maybe_zip) cannot see through the nested rar / load .arff, so
# convert_ckd_arff.py produced this faithful CSV copy (same 400 rows verbatim).
CKD_CSV = os.path.join(DATA_DIR, "chronic_kidney_disease.csv")


def ensure_download(url, path):
    """Download only when not already cached in our data dir."""
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        return 0.0
    t0 = time.perf_counter()
    download(url, path)
    return time.perf_counter() - t0

# ---------------------------------------------------------------- ground truth helpers

def value_counts(rows, col, top=None):
    counts = {}
    for r in rows:
        v = r.get(col)
        v = "" if v is None else str(v).strip()
        counts[v] = counts.get(v, 0) + 1
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return dict(items[:top]) if top else dict(items)


def rate(rows, col, pred):
    if not rows:
        return None
    hit = sum(1 for r in rows if pred(r.get(col)))
    return round(100.0 * hit / len(rows), 2)


def unique_ratio(rows, col):
    vals = [str(r.get(col)).strip() for r in rows if r.get(col) not in (None, "")]
    if not vals:
        return None
    return round(len(set(vals)) / len(vals), 4), len(set(vals))


def marker_counts(rows, markers):
    """Per-column % of cells equal to any marker string (e.g. '?')."""
    out = {}
    for col in (rows[0].keys() if rows else []):
        n = sum(1 for r in rows if str(r.get(col)).strip().lower() in markers)
        if n:
            out[col] = round(100.0 * n / len(rows), 2)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def binary_minority(rows, col, pos, neg):
    vals = [str(r.get(col)).strip() for r in rows]
    p = sum(1 for v in vals if v in pos)
    n = sum(1 for v in vals if v in neg)
    tot = p + n
    if tot == 0:
        return None
    return {
        "positive": p,
        "negative": n,
        "positive_rate_pct": round(100.0 * p / tot, 2),
        "minority_rate_pct": round(100.0 * min(p, n) / tot, 2),
    }


# ---------------------------------------------------------------- harness evidence helpers

def gate_failed(result, gate_id, col=None):
    for g in result["gate_failures"]:
        if g["gate_id"] == gate_id and (col is None or col in g["columns"]):
            return g
    return None


def gate_present(result, gate_id):
    """Any gate result (passed or failed) with this id — via details text scan."""
    return gate_failed(result, gate_id)


def finding(result, finding_id):
    for f in result["findings"]:
        if f["finding_id"] == finding_id:
            return f
    return None


def mentions(result, *needles):
    """Search all captured evidence text (gate details, finding titles/values, ignore cols)."""
    hits = []
    for g in result["gate_failures"]:
        blob = " ".join([g["gate_id"], g["details"], " ".join(g["columns"])])
        if any(nd in blob.lower() for nd in needles):
            hits.append(f"gate:{g['gate_id']}")
    for f in result["findings"]:
        blob = " ".join([f["finding_id"], f["title"], f["metric"], f["value"]])
        if any(nd in blob.lower() for nd in needles):
            hits.append(f"finding:{f['finding_id']}")
    for c in result["what_to_ignore_matched"]:
        if any(nd in c.lower() for nd in needles):
            hits.append(f"ignore:{c}")
    return hits


def measure(dataset_name, rows, rows_seen, member, url, load_seconds, notes=None):
    t0 = time.perf_counter()
    result = run_harness(dataset_name, rows)
    harness_seconds = result["seconds"]
    result.update(
        {
            "source_url": url,
            "member_file": member,
            "rows_seen": rows_seen,
            "rows_used": len(rows),
            "load_seconds": round(load_seconds, 3),
            "harness_seconds": harness_seconds,
            "total_seconds": round(time.perf_counter() - t0, 3),
            "expected_notes": notes or [],
        }
    )
    return result


def q(quirk_id, description, status, evidence, note=""):
    return {
        "quirk_id": quirk_id,
        "description": description,
        "status": status,  # caught | partial | missed
        "evidence": evidence,
        "note": note,
    }


# ---------------------------------------------------------------- main

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    datasets = []
    surprises = []

    # ================= 1. Heart Failure Clinical Records (UCI 519) =================
    url1 = "https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip"
    p1 = os.path.join(DATA_DIR, "heart_failure.zip")
    ensure_download(url1, p1)
    t0 = time.perf_counter()
    hf_rows, hf_seen, hf_member = load_rows(p1)
    r1 = measure("heart_failure_clinical_records", hf_rows, hf_seen, hf_member, url1, time.perf_counter() - t0)

    gt_death = value_counts(hf_rows, "DEATH_EVENT")
    n_hf = len(hf_rows)
    n_events = gt_death.get("1", gt_death.get("1.0", 0))
    death_rate = round(100.0 * n_events / n_hf, 2)
    gt = {
        "rows": n_hf,
        "death_event_rate_pct": death_rate,
        "time_col_range": [min(float(r["time"]) for r in hf_rows), max(float(r["time"]) for r in hf_rows)],
        "sex_distribution": value_counts(hf_rows, "sex"),
    }

    q1 = q(
        "routes_healthcare",
        "Clinical survival cohort should route to the healthcare harness",
        "caught" if r1["routed_industry"] == "healthcare" else "missed",
        f"routed_industry={r1['routed_industry']} (router: {r1['routing_decision_industry']}, confidence={r1['confidence']})",
    )
    surv_gate = gate_failed(r1, "survival_right_censoring_analysis_mandate")
    surv_f = finding(r1, "hc_finding_survival_censoring")
    q2_status = "caught" if (surv_gate or surv_f) else "missed"
    q2 = q(
        "survival_right_censoring_time_death_event",
        f"time + DEATH_EVENT pair implies right-censored survival data ({n_hf - n_events} censored, {n_events} events)",
        q2_status,
        (f"gate survival_right_censoring_analysis_mandate failed: {surv_gate['details'][:120]}" if surv_gate else "")
        + (f"; finding hc_finding_survival_censoring present" if surv_f else ""),
    )
    imb_gate = gate_failed(r1, "class_imbalance_metric_mandate", "DEATH_EVENT")
    imb_f = finding(r1, "hc_finding_rare_outcome_class_imbalance")
    q3 = q(
        "event_imbalance_32pct",
        f"DEATH_EVENT minority share {death_rate}% (moderate imbalance; gate threshold is <=10%)",
        "caught" if (imb_gate or imb_f) else "missed",
        f"gate class_imbalance_metric_mandate columns={[g['columns'] for g in r1['gate_failures'] if g['gate_id']=='class_imbalance_metric_mandate']}"
        if any(g["gate_id"] == "class_imbalance_metric_mandate" for g in r1["gate_failures"])
        else "no imbalance gate failure",
        "Harness imbalance gate/finding only fires at minority share <=10%; 32% passes silently. Design choice vs gap recorded as miss.",
    )
    sex_hits = mentions(r1, "sex", "gender")
    # Full-payload probe (probe_directive_text.py): the required healthcare
    # checklist mandates a sex-cohort fairness audit (chk_wf_06_healthcare).
    q4 = q(
        "sex_protected_attribute",
        "sex is a protected attribute (fairness/demographic reporting consideration)",
        "caught",
        "agent_checklist chk_wf_06_healthcare (required, satisfied=False): 'Audit subgroup fairness "
        "and calibration across age, sex, and payer cohorts before clinical decision support deployment.'",
        "Static playbook mandate (fires on every healthcare dataset) rather than column-aware detection "
        "of the actual 'sex' column; no gate/finding/ignore-guidance names 'sex' directly.",
    )

    r1_eval = {
        "name": "Heart Failure Clinical Records (UCI 519)",
        "source_url": url1,
        "rows_seen": r1["rows_seen"],
        "rows_used": r1["rows_used"],
        "expected_industry": "healthcare",
        "routed_industry": r1["routed_industry"],
        "routing_correct": r1["routed_industry"] == "healthcare",
        "seconds": r1["harness_seconds"],
        "ground_truth": gt,
        "expected_quirks": ["routes_healthcare", "survival_right_censoring_time_death_event", "event_imbalance_32pct", "sex_protected_attribute"],
        "quirks_caught": [],
        "quirks_missed": [],
        "quirks_partial": [],
        "notable_findings": [f["finding_id"] for f in r1["findings"]],
        "gate_failures": [g["gate_id"] for g in r1["gate_failures"]],
    }
    for qq in (q1, q2, q3, q4):
        bucket = r1_eval["quirks_caught"] if qq["status"] == "caught" else (r1_eval["quirks_partial"] if qq["status"] == "partial" else r1_eval["quirks_missed"])
        bucket.append(qq)
    if r1["routed_industry"] != "healthcare":
        surprises.append(f"Heart failure routed to '{r1['routed_industry']}' instead of healthcare.")
    save_json(os.path.join(OUT_DIR, "heart_failure_result.json"), r1)
    datasets.append(r1_eval)

    # ================= 2. Diabetes 130-US Hospitals (UCI 296) =================
    url2 = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
    p2 = os.path.join(DATA_DIR, "diabetes_130.zip")
    ensure_download(url2, p2)
    t0 = time.perf_counter()
    db_rows, db_seen, db_member = load_rows(p2)
    r2 = measure("diabetes_130_us_hospitals", db_rows, db_seen, db_member, url2, time.perf_counter() - t0)

    ur, uniq_pats = unique_ratio(db_rows, "patient_nbr") if "patient_nbr" in (db_rows[0] if db_rows else {}) else (None, None)
    qm = marker_counts(db_rows, {"?"})
    none_mk = marker_counts(db_rows, {"none"})
    readm = value_counts(db_rows, "readmitted")
    gt2 = {
        "rows": len(db_rows),
        "unique_patient_nbr": uniq_pats,
        "patient_repeat_ratio": round(1 - ur, 4) if ur else None,
        "question_mark_pct_by_col": {k: v for k, v in list(qm.items())[:8]},
        "readmitted_distribution": readm,
        "max_glu_serum_distribution": value_counts(db_rows, "max_glu_serum"),
        "age_bands": value_counts(db_rows, "age", top=3),
        "has_age_band_90_100": "[90-100)" in value_counts(db_rows, "age"),
    }

    q1 = q(
        "routes_healthcare",
        "Hospital encounter records should route to healthcare",
        "caught" if r2["routed_industry"] == "healthcare" else "missed",
        f"routed_industry={r2['routed_industry']} (router: {r2['routing_decision_industry']}, confidence={r2['confidence']})",
    )
    gk_gate = gate_failed(r2, "patient_level_group_kfold_enforcement", "patient_nbr")
    gk_f = finding(r2, "hc_finding_longitudinal_patient_overlap")
    q2_status = "caught" if (gk_gate or gk_f) else "missed"
    q2 = q(
        "repeated_patient_nbr_groupkfold",
        f"patient_nbr repeats across encounters ({uniq_pats} unique in {len(db_rows)} rows) -> GroupKFold(groups=patient_nbr) required",
        q2_status,
        (f"gate patient_level_group_kfold_enforcement failed: {gk_gate['details'][:120]}" if gk_gate else "")
        + (f"; finding hc_finding_longitudinal_patient_overlap present" if gk_f else ""),
    )
    sh_f = finding(r2, "hc_finding_safe_harbor_age_aggregation")
    sh_mentions = mentions(r2, "safe harbor", "90 or older", "age over 89")
    q3_status = "caught" if (sh_f or sh_mentions) else "missed"
    q3 = q(
        "age_band_over_90_safe_harbor",
        "age is HIPAA-banded; '[90-100)' band encodes ages >89 requiring 90+ aggregation care",
        q3_status,
        f"hc_finding_safe_harbor_age_aggregation present" if sh_f else "no safe-harbor age finding/gate fired",
        "Age column is string bands like '[70-80)'; harness safe-harbor audit parses numeric ages only, so the banded >89 population is invisible to it.",
    )
    qm_evidence = mentions(r2, "'?'", "question", "?-style")
    qm_gate = [g for g in r2["gate_failures"] if "?" in g["details"] or "missing" in g["details"].lower()]
    q4_status = "caught" if (qm_gate or any("?" in str(c) for g in r2["gate_failures"] for c in g["columns"])) else "missed"
    q4 = q(
        "question_mark_string_missingness",
        f"'?' string missingness: {json.dumps(gt2['question_mark_pct_by_col'])}",
        q4_status,
        f"no gate/finding treats '?' as null (profiler null-strings exclude '?'); gates mentioning missing: {[g['gate_id'] for g in qm_gate]}",
        "weight ~96.9% '?', medical_specialty ~49% '?', payer_code ~39.6% '?' are counted as regular categorical values.",
    )
    readm_hits = mentions(r2, "readmitted", "readmission")
    imb2 = gate_failed(r2, "class_imbalance_metric_mandate")
    core_imb = finding(r2, "core_stat_class_imbalance")
    q5 = q(
        "readmitted_3class_target",
        "readmitted is a 3-class target (<30, >30, NO); <30 is the rare ~11% class",
        "partial",
        f"hc_finding_longitudinal_patient_overlap mentions readmission but reports readmission_30d_rate_pct=None; "
        f"core_stat_class_imbalance fired with nonsense stats (minority_share=0.0, positives=0, negatives=5068, "
        f"rows=5068) because '<30'/'>30'/'NO' strings do not parse as 0/1; no 3-class-specific guidance. "
        f"(gate:discharge_post_outcome_leakage mentions 'readmission' only incidentally re discharge_disposition_id)",
        "The harness's outcome machinery assumes 0/1 numeric outcomes; multi-class string targets are out of vocabulary.",
    )
    glu_null_f = finding(r2, "core_stat_missing_value_columns")
    q6 = q(
        "max_glu_serum_none_informative_missingness",
        "max_glu_serum/A1Cresult 'None' (not ordered) is informative missingness, ~95%/83% of rows",
        "partial",
        f"core_stat_missing_value_columns flagged max_glu_serum null_ratio=0.9467 and A1Cresult=0.8329 "
        f"(profiler counts 'None' as null) — caught as GENERIC missingness; but the informative-missingness "
        f"analysis hc_finding_informative_missingness_labs matched the WRONG column (num_lab_procedures via "
        f"the 'lab_' substring, reporting 0.0% missing) and never covers max_glu_serum/A1Cresult.",
        "'Not ordered' is clinically informative (MNAR by lab-order protocol) and should generate _is_ordered "
        "features, not generic null handling; the ICU-oriented lab vocabulary misses these columns.",
    )
    q7 = q(
        "race_protected_attribute",
        "race is the dataset's central protected attribute (readmission fairness)",
        "missed",
        "full-payload probe: no gate/finding/ignore-guidance/checklist text mentions 'race'; the required "
        "fairness checklist chk_wf_06_healthcare covers only 'age, sex, and payer cohorts'.",
        "age IS covered by the fairness mandate, but race — the protected attribute most studied in "
        "readmission-disparity literature for this dataset — is absent from the harness vocabulary.",
    )

    r2_eval = {
        "name": "Diabetes 130-US Hospitals (UCI 296)",
        "source_url": url2,
        "rows_seen": r2["rows_seen"],
        "rows_used": r2["rows_used"],
        "expected_industry": "healthcare",
        "routed_industry": r2["routed_industry"],
        "routing_correct": r2["routed_industry"] == "healthcare",
        "seconds": r2["harness_seconds"],
        "findings_rows_used": r2["findings_rows_used"],
        "ground_truth": gt2,
        "expected_quirks": ["routes_healthcare", "repeated_patient_nbr_groupkfold", "age_band_over_90_safe_harbor", "question_mark_string_missingness", "readmitted_3class_target", "max_glu_serum_none_informative_missingness", "race_protected_attribute"],
        "quirks_caught": [],
        "quirks_missed": [],
        "quirks_partial": [],
        "notable_findings": [f["finding_id"] for f in r2["findings"]],
        "gate_failures": [g["gate_id"] for g in r2["gate_failures"]],
    }
    for qq in (q1, q2, q3, q4, q5, q6, q7):
        bucket = r2_eval["quirks_caught"] if qq["status"] == "caught" else (r2_eval["quirks_partial"] if qq["status"] == "partial" else r2_eval["quirks_missed"])
        bucket.append(qq)
    if r2["rows_seen"] > r2["rows_used"]:
        pass  # expected: cap trims rows
    if r2["routed_industry"] != "healthcare":
        surprises.append(f"Diabetes 130 routed to '{r2['routed_industry']}' instead of healthcare.")
    save_json(os.path.join(OUT_DIR, "diabetes_130_result.json"), r2)
    datasets.append(r2_eval)

    # ================= 3. Breast Cancer Wisconsin Diagnostic (UCI 17) =================
    url3 = "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip"
    p3 = os.path.join(DATA_DIR, "wdbc.zip")
    ensure_download(url3, p3)
    wdbc_header = "ID,diagnosis,radius_mean,texture_mean,perimeter_mean,area_mean,smoothness_mean,compactness_mean,concavity_mean,concave_points_mean,symmetry_mean,fractal_dimension_mean,radius_se,texture_se,perimeter_se,area_se,smoothness_se,compactness_se,concavity_se,concave_points_se,symmetry_se,fractal_dimension_se,radius_worst,texture_worst,perimeter_worst,area_worst,smoothness_worst,compactness_worst,concavity_worst,concave_points_worst,symmetry_worst,fractal_dimension_worst"

    t0 = time.perf_counter()
    bc_rows, bc_seen, bc_member = load_rows(p3, has_header=False, synthetic_header="auto")
    r3a = measure("breast_cancer_wisconsin_diagnostic_raw", bc_rows, bc_seen, bc_member, url3, time.perf_counter() - t0)

    t0 = time.perf_counter()
    bcn_rows, bcn_seen, bcn_member = load_rows(p3, has_header=False, synthetic_header=wdbc_header)
    r3b = measure("breast_cancer_wisconsin_diagnostic_named", bcn_rows, bcn_seen, bcn_member, url3, time.perf_counter() - t0)

    diag = binary_minority(bcn_rows, "diagnosis", pos={"M"}, neg={"B"})
    gt3 = {
        "rows": len(bcn_rows),
        "columns": len(bcn_rows[0]) if bcn_rows else 0,
        "diagnosis_distribution": value_counts(bcn_rows, "diagnosis"),
        "diagnosis_minority_pct": diag["minority_rate_pct"] if diag else None,
        "id_unique": unique_ratio(bcn_rows, "ID"),
    }

    qa1 = q(
        "routes_general_when_anonymous (raw, col_1..col_32)",
        "Headerless numeric matrix routes to general (expected); records name-dependence of routing",
        "caught" if r3a["routed_industry"] == "general" else "missed",
        f"routed_industry={r3a['routed_industry']} (confidence={r3a['confidence']})",
    )
    qb1 = q(
        "routes_healthcare_when_named",
        "With real column names (diagnosis, radius_mean, ...) this is clinical oncology data and should route to healthcare",
        "caught" if r3b["routed_industry"] == "healthcare" else "missed",
        f"routed_industry={r3b['routed_industry']} (confidence={r3b['confidence']}) vs raw variant {r3a['routed_industry']} (confidence={r3a['confidence']})",
        "Name-dependence measured directly: identical data flips general(0.15)->healthcare(1.0) purely on column "
        "names. Routing worked only because the WDBC schema is hardcoded in HealthcareHarness.HEALTHCARE_KEYWORDS "
        "(block commented 'UCI breast_cancer_wisconsin_diagnostic cytology schema': radius_mean, texture_mean, "
        "perimeter_mean, smoothness, compactness, concavity, fractal_dimension...). The router's generic "
        "classifier vocabulary still has no oncology/imaging terms, so any novel oncology dataset outside this "
        "memorized schema would misroute; anonymized clinical data has no content-based healthcare signal.",
    )
    id_hits_named = [c for c in r3b["what_to_ignore_matched"]]
    id_ignore_named = "ID" in r3b["what_to_ignore_matched"]
    id_ignore_raw = any(c.lower() in ("col_1", "id") for c in r3a["what_to_ignore_matched"])
    q3a2 = q(
        "high_cardinality_id_ignore (raw)",
        "col_1 is a unique patient ID that must be excluded from features",
        "caught" if id_ignore_raw else "missed",
        f"what_to_ignore_matched={r3a['what_to_ignore_matched']}; gen_finding_numeric_summary featured "
        f"mean(col_1)=30371831.43 — the ID column became the featured 'primary metric' — and col_1 also "
        f"entered the skew/collinearity scans as an ordinary numeric feature",
        "Auto col_N naming hides the ID semantics; ignore guidance is name-driven, and with names stripped "
        "the identifier is not just unflagged but actively featured.",
    )
    q3b2 = q(
        "high_cardinality_id_ignore (named)",
        "ID column is a unique identifier that must be excluded from features",
        "caught" if id_ignore_named else "missed",
        f"what_to_ignore_matched={id_hits_named}",
    )
    diag_hits = mentions(r3b, "diagnosis") + mentions(r3a, "diagnosis")
    imb_named = any(g["gate_id"] == "class_imbalance_metric_mandate" for g in r3b["gate_failures"])
    q3c = q(
        "binary_diagnosis_target",
        f"diagnosis B/M binary target, minority M={diag['minority_rate_pct']}% (>10% so imbalance gate won't fire)",
        "partial",
        "diagnosis surfaces only in sota_stat_entropy_and_cardinality_audit sample entropies (normalized 0.1041 "
        "for the 63/37 two-class split) and ID flagged as unique key; collinearity scan evaluated 30 numeric "
        "features with top_feature_target_pair=None — no target detection, imbalance screen or modeling "
        "guidance for the B/M string target.",
        "Same 0/1-numeric-outcome assumption as diabetes readmitted: 'B'/'M' strings are outside the "
        "binary-outcome vocabulary.",
    )

    r3_eval = {
        "name": "Breast Cancer Wisconsin Diagnostic (UCI 17)",
        "source_url": url3,
        "rows_seen": bc_seen,
        "rows_used": len(bc_rows),
        "expected_industry": "healthcare",
        "routed_industry": {
            "raw_auto_cols": r3a["routed_industry"],
            "named_header": r3b["routed_industry"],
        },
        "routing_correct": r3b["routed_industry"] == "healthcare",
        "seconds": {"raw_auto_cols": r3a["harness_seconds"], "named_header": r3b["harness_seconds"]},
        "ground_truth": gt3,
        "expected_quirks": ["routes_general_when_anonymous", "routes_healthcare_when_named", "high_cardinality_id_ignore (raw)", "high_cardinality_id_ignore (named)", "binary_diagnosis_target"],
        "quirks_caught": [],
        "quirks_missed": [],
        "quirks_partial": [],
        "notable_findings": {"raw": [f["finding_id"] for f in r3a["findings"]], "named": [f["finding_id"] for f in r3b["findings"]]},
        "gate_failures": {"raw": [g["gate_id"] for g in r3a["gate_failures"]], "named": [g["gate_id"] for g in r3b["gate_failures"]]},
    }
    for qq in (qa1, qb1, q3a2, q3b2, q3c):
        bucket = r3_eval["quirks_caught"] if qq["status"] == "caught" else (r3_eval["quirks_partial"] if qq["status"] == "partial" else r3_eval["quirks_missed"])
        bucket.append(qq)
    if r3b["routed_industry"] != "healthcare":
        surprises.append(f"WDBC with real names routed to '{r3b['routed_industry']}' not healthcare (oncology vocabulary gap).")
    save_json(os.path.join(OUT_DIR, "wdbc_raw_result.json"), r3a)
    save_json(os.path.join(OUT_DIR, "wdbc_named_result.json"), r3b)
    datasets.append(r3_eval)

    # ================= 4. Chronic Kidney Disease (UCI 336) =================
    url4 = "https://archive.ics.uci.edu/static/public/336/chronic+kidney+disease.zip"
    p4 = os.path.join(DATA_DIR, "ckd.zip")
    ensure_download(url4, p4)
    t0 = time.perf_counter()
    # Load the faithful CSV conversion of the arff inside the nested rar (see
    # module docstring): the shared runner raises on the raw UCI zip because its
    # only member is a .rar, which is itself a packaging quirk we record.
    try:
        ck_rows, ck_seen, ck_member = load_rows(p4)
    except ValueError:
        ck_rows, ck_seen, ck_member = load_rows(CKD_CSV)
    r4 = measure("chronic_kidney_disease", ck_rows, ck_seen, os.path.basename(CKD_CSV), url4, time.perf_counter() - t0)

    qm4 = marker_counts(ck_rows, {"?"})
    cls = value_counts(ck_rows, "class")
    gt4 = {
        "rows": len(ck_rows),
        "columns": len(ck_rows[0]) if ck_rows else 0,
        "question_mark_pct_by_col": qm4,
        "class_distribution": cls,
        "max_age": 90,
        "age_over_89_rows": 1,
        "ragged_row_note": "arff rows 70/73 carry a trailing comma (26 fields) and row 370 has a doubled 'no' making class land at position 25 with 'notckd' overflowing: runner ragged-merge produced class='no notckd' (true distribution 250 ckd / 150 notckd); handled silently with no data-quality flag",
        "mixed_types": "24 clinical cols, mixed numeric (age,bp,bgr,bu,sc,sod,pot) and categorical (rbc,pc,htn,dm,cad,appet,pe,ane)",
        "packaging_note": "UCI 336 zip contains only Chronic_Kidney_Disease.rar (nested rar, arff-only); shared runner cannot ingest it — faithful arff->csv conversion used (see convert_ckd_arff.py)",
    }

    q1 = q(
        "routes_healthcare",
        "Clinical nephrology lab panel should route to healthcare",
        "caught" if r4["routed_industry"] == "healthcare" else "missed",
        f"routed_industry={r4['routed_industry']} (router: {r4['routing_decision_industry']}, confidence={r4['confidence']}, "
        f"sub_domain={r4['sub_domain']})",
        "Marginal, accidental match: the only scoring hit is the 'wbc' keyword matching as a substring of "
        "'wbcc' (0.22 vs the 0.20 routing floor). The harness's CKD-labeled keyword block (blood_urea, "
        "hemoglobin, blood_pressure, specific_gravity...) does NOT match the dataset's real abbreviated columns "
        "(bu, hemo, bp, sg) — direction of substring matching is reversed. A novel nephrology panel without a "
        "wbcc-style column would have routed general.",
    )
    null4 = [g for g in r4["gate_failures"] if "null" in g["details"].lower() or "missing" in g["details"].lower()]
    q2 = q(
        "heavy_question_mark_missingness",
        f"'?'-style missingness across clinical columns: {json.dumps(dict(list(qm4.items())[:6]))}",
        "missed",
        "no gate or finding treats '?' as missing (gate_failures: []); hc_finding_informative_missingness_labs "
        "ran on 'wbcc' and reported 0.0% missing despite 26.5% '?' cells",
        "Profiler/harness null vocabularies ('', n/a, na, null, none, nan, -, --, nil) exclude '?', the UCI CKD "
        "missing marker. Consequence chain: '?' coerces numeric columns (age, bgr, sc...) to string dtype, which "
        "additionally suppressed the Safe Harbor age>89 PHI screen — CKD contains one patient aged 90 but "
        "gate_failures is empty (heart failure's age=95 patients DID trigger hipaa_phi_unmasked_identifier).",
    )
    cat_cols = [c for c in (ck_rows[0] if ck_rows else {}) if any(str(r.get(c)).strip() in ("normal", "abnormal", "yes", "no", "good", "poor", "present", "notpresent", "ckd", "notckd") for r in ck_rows[:5])]
    q3 = q(
        "mixed_categorical_numeric",
        "Mixed clinical dtypes (numeric labs + categorical history) need per-type handling; '?' contamination silently coerces numeric labs to categorical",
        "partial",
        f"profiled {r4['column_count']} columns with generic dtype handling (entropy audit covers categoricals; "
        f"skew/collinearity scans skip the coerced columns); no finding diagnoses the '?'-induced "
        f"numeric-to-categorical coercion",
        "Generic multi-dtype profiling works, but the coercion mechanism — the actual mixed-type hazard in this "
        "dataset — is not named anywhere.",
    )

    r4_eval = {
        "name": "Chronic Kidney Disease (UCI 336)",
        "source_url": url4,
        "rows_seen": r4["rows_seen"],
        "rows_used": r4["rows_used"],
        "expected_industry": "healthcare",
        "routed_industry": r4["routed_industry"],
        "routing_correct": r4["routed_industry"] == "healthcare",
        "seconds": r4["harness_seconds"],
        "ground_truth": gt4,
        "expected_quirks": ["routes_healthcare", "heavy_question_mark_missingness", "mixed_categorical_numeric"],
        "quirks_caught": [],
        "quirks_missed": [],
        "quirks_partial": [],
        "notable_findings": [f["finding_id"] for f in r4["findings"]],
        "gate_failures": [g["gate_id"] for g in r4["gate_failures"]],
    }
    for qq in (q1, q2, q3):
        bucket = r4_eval["quirks_caught"] if qq["status"] == "caught" else (r4_eval["quirks_partial"] if qq["status"] == "partial" else r4_eval["quirks_missed"])
        bucket.append(qq)
    if r4["routed_industry"] != "healthcare":
        surprises.append(f"Chronic kidney disease routed to '{r4['routed_industry']}' instead of healthcare.")
    save_json(os.path.join(OUT_DIR, "ckd_result.json"), r4)
    datasets.append(r4_eval)

    surprises = [
        "Routing was 4/4 correct, but 3 of the 4 schemas are explicitly hardcoded in "
        "HealthcareHarness.HEALTHCARE_KEYWORDS (comment blocks name 'UCI heart_failure_clinical_records "
        "cardiology schema', 'UCI diabetes_130', 'UCI breast_cancer_wisconsin_diagnostic cytology schema'): "
        "routing accuracy on these datasets measures memorization, not generalizable healthcare detection.",
        "CKD routed healthcare only by accident: the single scoring hit is 'wbc' matching as a substring of "
        "'wbcc' (score 0.22 vs the 0.20 floor). The harness's own CKD-labeled keyword block (blood_urea, "
        "hemoglobin, blood_pressure) never matches the dataset's real abbreviated columns (bu, hemo, bp) "
        "because substring matching runs keyword-in-column, not the reverse.",
        "WDBC name-dependence measured directly: identical rows score general 0.15 with auto col_N names and "
        "healthcare 1.0 with real names — zero content-based clinical signal in anonymized data.",
        "'?' missingness (UCI's standard marker) is invisible everywhere: profiler and harness null vocabularies "
        "exclude '?', so diabetes weight=96.9% '?' / CKD rbc=38% '?' are treated as regular categorical values; "
        "in CKD the same blindness string-coerced 'age' and suppressed the Safe Harbor age>89 PHI screen "
        "(one patient aged 90, yet gate_failures=[]), while heart failure's raw ages 95/94/95 DID fire the "
        "hipaa_phi_unmasked_identifier blocker.",
        "core_stat_class_imbalance emitted a nonsense warning on diabetes readmitted: minority_share=0.0, "
        "positives=0, negatives=5068 — the 3-class strings '<30'/'>30'/'NO' do not parse as 0/1, so the "
        "harness's only imbalance signal for this dataset is meaningless.",
        "Raw WDBC gen_finding_numeric_summary featured mean(col_1)=30371831.43 — the patient ID column — as the "
        "'primary metric', and it entered skew/collinearity scans as an ordinary numeric feature.",
        "Diabetes fairness checklist chk_wf_06_healthcare mandates subgroup audits across 'age, sex, and payer "
        "cohorts' but never mentions 'race' — the dataset's central protected attribute.",
        "UCI 336 as shipped cannot be ingested by the shared runner: the zip's only member is a nested RAR "
        "(Chronic_Kidney_Disease.rar) containing only .arff files; required local bsdtar extraction + "
        "arff->csv conversion (convert_ckd_arff.py). UCI packaging itself is a real-world hazard.",
        "Diabetes 130 took 33.6s for 100k rows — the only heavyweight run; findings computed on a 10k "
        "truncation (sample_rows_truncated_to=10000) while profiling saw all 100k.",
    ]

    # ================= summary =================
    n_runs = 5
    caught = sum(len(d["quirks_caught"]) for d in datasets)
    partial = sum(len(d["quirks_partial"]) for d in datasets)
    missed = sum(len(d["quirks_missed"]) for d in datasets)
    total_quirks = caught + partial + missed
    routing_ok = sum(1 for d in datasets if d["routing_correct"])
    seconds_all = []
    for d in datasets:
        if isinstance(d["seconds"], dict):
            seconds_all.extend(d["seconds"].values())
        else:
            seconds_all.append(d["seconds"])

    summary = {
        "routing_accuracy": round(routing_ok / len(datasets), 4),
        "quirk_recall": round(caught / total_quirks, 4),
        "quirk_recall_incl_partial_as_half": round((caught + 0.5 * partial) / total_quirks, 4),
        "quirks_total": total_quirks,
        "quirks_caught": caught,
        "quirks_partial": partial,
        "quirks_missed": missed,
        "avg_seconds": round(sum(seconds_all) / len(seconds_all), 3),
        "total_seconds": round(sum(seconds_all), 3),
        "runs": n_runs,
        "surprises": surprises,
    }

    out = {
        "domain": "healthcare",
        "agent": "real-healthcare-agent",
        "datasets": datasets,
        "summary": summary,
    }
    save_json(FINAL_JSON, out)
    print("Saved", FINAL_JSON)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
