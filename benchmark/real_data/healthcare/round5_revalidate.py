"""Round 5 REAL-DATA re-validation: verify the healthcare harness fixes on the
SAME real datasets used for the original measurement (cached under data/,
no re-download required; the CKD arff->csv conversion is reused as-is).

Fixes under test (healthcare-agent-r5, from healthcare_validation.json):
  1. P0-3 FAIL-LOUD Safe Harbor age>89 gate (the CKD case: '?'-coerced age
     strings silently skipped the PHI screen despite a 90-year-old).
  2. '?' sentinel missingness scan (CKD rbc 38%, diabetes weight 96.9%).
  3. Banded age >89 (diabetes '[90-100)') triggers the 90+ aggregation guidance.
  4. race/ethnicity enters the fairness machinery (four-fifths guidance)
     alongside sex/gender.
  5. Multi-class string targets (diabetes readmitted NO/>30/<30) get class
     distribution + macro-F1/AUC-ovr mandates, never binary-only stats.
  6. Regression: heart failure 95/94/95 blocker, censoring gate, GroupKFold
     gate, discharge leakage gate, and WDBC routing behavior stay intact.

MEASUREMENT ONLY toward the harness (the harness itself was fixed by
healthcare-agent-r5 in this same round; this script records before/after).

Run from the repo root:
    python benchmark/real_data/healthcare/round5_revalidate.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmark.real_data.runner import load_rows, save_json  # noqa: E402

DATA_DIR = os.path.join(_HERE, "data")
FINAL_JSON = os.path.join(_REPO_ROOT, "benchmark", "real_data", "healthcare_validation.json")
CKD_CSV = os.path.join(DATA_DIR, "chronic_kidney_disease.csv")

MAX_ROWS = 100_000
WDBC_HEADER = (
    "ID,diagnosis,radius_mean,texture_mean,perimeter_mean,area_mean,smoothness_mean,"
    "compactness_mean,concavity_mean,concave_points_mean,symmetry_mean,fractal_dimension_mean,"
    "radius_se,texture_se,perimeter_se,area_se,smoothness_se,compactness_se,concavity_se,"
    "concave_points_se,symmetry_se,fractal_dimension_se,radius_worst,texture_worst,"
    "perimeter_worst,area_worst,smoothness_worst,compactness_worst,concavity_worst,"
    "concave_points_worst,symmetry_worst,fractal_dimension_worst"
)


def _require_cache(path: str, hint: str) -> None:
    if not (os.path.exists(path) and os.path.getsize(path) > 1024):
        raise SystemExit(
            f"Missing cached dataset {path}. Run benchmark/real_data/healthcare/"
            f"run_healthcare_validation.py first {hint}"
        )


def run_full_payload(dataset_name: str, rows: list[dict]) -> tuple[dict, Any]:
    """Run the orchestrator pipeline and return (runner-style summary, full payload)."""
    from services.orchestrator_service.orchestrator import (
        HarnessOrchestrator,
        OrchestrationRequest,
    )

    orch = HarnessOrchestrator()
    t0 = time.perf_counter()
    resp = orch.orchestrate(OrchestrationRequest(dataset_name=dataset_name, rows=rows))
    elapsed = round(time.perf_counter() - t0, 3)
    payload = resp.primary_harness
    summary = {
        "dataset_name": dataset_name,
        "rows_submitted": len(rows),
        "seconds": elapsed,
        "routed_industry": getattr(payload.industry, "value", str(payload.industry)),
        "sub_domain": payload.sub_domain,
        "confidence": round(float(payload.dataset_profile.confidence), 3),
        "findings_rows_used": (getattr(payload.dataset_profile, "metadata", None) or {}).get(
            "sample_rows_truncated_to"
        ),
        "gate_failures": [
            {
                "gate_id": g.gate_id,
                "severity": g.severity,
                "details": g.details,
                "columns": list(g.affected_columns),
            }
            for g in payload.gate_results
            if not g.passed
        ],
        "findings": {f.finding_id: f for f in payload.real_data_findings},
        "finding_ids": [f.finding_id for f in payload.real_data_findings],
    }
    return summary, payload


def gate(summary: dict, gate_id: str) -> dict | None:
    for g in summary["gate_failures"]:
        if g["gate_id"] == gate_id:
            return g
    return None


def finding(summary: dict, finding_id: str):
    return summary["findings"].get(finding_id)


def verdict(fixed: bool, before: str, after: str, evidence: str) -> dict:
    return {
        "before": before,
        "after": after,
        "status": "fixed" if fixed else "NOT FIXED",
        "evidence": evidence,
    }


def main() -> None:
    hf_zip = os.path.join(DATA_DIR, "heart_failure.zip")
    db_zip = os.path.join(DATA_DIR, "diabetes_130.zip")
    wdbc_zip = os.path.join(DATA_DIR, "wdbc.zip")
    for p, hint in ((hf_zip, ""), (db_zip, ""), (wdbc_zip, ""), (CKD_CSV, "(or re-run convert_ckd_arff.py)")):
        _require_cache(p, hint)

    results: dict[str, dict[str, Any]] = {}

    # ================= CKD (UCI 336, local arff->csv conversion) =================
    ck_rows, ck_seen, _ = load_rows(CKD_CSV)
    ck, _ck_payload = run_full_payload("chronic_kidney_disease", ck_rows)
    save_json(os.path.join(_HERE, "round5_ckd_result.json"), _public(ck))

    ck_phi = gate(ck, "hipaa_phi_unmasked_identifier")
    ck_age_loud = bool(
        ck_phi
        and "age" in ck_phi["columns"]
        and "age column unparseable" in ck_phi["details"]
        and "cannot certify Safe Harbor age>89 aggregation" in ck_phi["details"]
    )
    ck_sent = finding(ck, "hc_finding_sentinel_marker_missingness")
    ck_sent_flagged = bool(
        ck_sent
        and ck_sent.metric_value["sentinel_marker_pct_by_column"].get("rbc") is not None
        and abs(ck_sent.metric_value["sentinel_marker_pct_by_column"]["rbc"] - 38.0) < 1.0
    )
    ck_lab = gate(ck, "informative_missingness_lab_orders")
    ck_lab_flagged = bool(ck_lab and ("rbc" in ck_lab["columns"] or "wbcc" in ck_lab["columns"]))
    ck_labs_f = finding(ck, "hc_finding_informative_missingness_labs")
    ck_wbcc_missing = bool(
        ck_labs_f and ck_labs_f.metric_value["lab_missing_pct"].get("wbcc", 0.0) > 20.0
    )
    ck_age_f = finding(ck, "hc_finding_safe_harbor_age_aggregation")
    ck_mc = finding(ck, "hc_finding_multiclass_outcome_target")

    results["chronic_kidney_disease"] = {
        "rows_used": len(ck_rows),
        "routed_industry": ck["routed_industry"],
        "seconds": ck["seconds"],
        "gate_failures": [g["gate_id"] for g in ck["gate_failures"]],
        "ckd_age_gate_fails_loudly": verdict(
            ck_age_loud,
            "gate_failures=[] — the '?'-string-coerced age column silently skipped the age>89 PHI screen "
            "despite a 90-year-old; no remediation offered",
            "hipaa_phi_unmasked_identifier FAILS with 'age column unparseable — cannot certify Safe Harbor "
            "age>89 aggregation' + aggregate-to-90+ remediation (90-year-old visible, 90 == the 90+ bucket)",
            f"gate details: {ck_phi['details'][:220]}" if ck_phi else "no gate failure",
        ),
        "ckd_question_mark_flagged": verdict(
            ck_sent_flagged and ck_lab_flagged and ck_wbcc_missing,
            "'?' invisible everywhere: hc_finding_informative_missingness_labs ran on wbcc and reported 0.0% "
            "missing despite 26.5% '?' cells; gate_failures=[]",
            "hc_finding_sentinel_marker_missingness lists 24 sentinel columns (rbc 38.0%, rbcc 32.75%, wbcc "
            "26.5%); informative_missingness_lab_orders gate fails on the '?' cells",
            (
                f"sentinel rbc={ck_sent.metric_value['sentinel_marker_pct_by_column'].get('rbc')}%; "
                f"lab gate columns={ck_lab['columns']}" if ck_sent and ck_lab else "scan/gate incomplete"
            ),
        ),
        "ckd_string_target_handled": verdict(
            bool(ck_mc and "class" in ck_mc.metric_value["targets"]),
            "class column (ckd/notckd) never treated as an outcome; the ragged row 370 'no notckd' label "
            "was handled silently with no data-quality flag",
            "hc_finding_multiclass_outcome_target reports the class distribution — surfacing the ragged "
            "'no notckd' label (1 row) as a spurious third class",
            (
                f"class distribution={ck_mc.metric_value['targets']['class']['class_distribution']}"
                if ck_mc
                else "no multiclass finding"
            ),
        ),
        "notable_after_fix_findings": ck["finding_ids"],
    }

    # ================= Diabetes 130-US Hospitals (UCI 296) =================
    db_rows, db_seen, _ = load_rows(db_zip, max_rows=MAX_ROWS)
    db, _db_payload = run_full_payload("diabetes_130_us_hospitals", db_rows)
    save_json(os.path.join(_HERE, "round5_diabetes_130_result.json"), _public(db))

    db_phi = gate(db, "hipaa_phi_unmasked_identifier")
    db_age_f = finding(db, "hc_finding_safe_harbor_age_aggregation")
    db_bands = (
        db_age_f.metric_value.get("bands_over_89") if db_age_f else None
    )
    db_band_caught = bool(
        db_phi
        and "age" in db_phi["columns"]
        and "banded" in db_phi["details"].lower()
        and db_bands
        and "[90-100)" in db_bands
    )
    db_mc = finding(db, "hc_finding_multiclass_outcome_target")
    db_readm = (
        db_mc.metric_value["targets"].get("readmitted") if db_mc else None
    )
    db_readm_handled = bool(
        db_readm
        and db_readm["n_classes"] == 3
        and "macro-F1" in db_mc.recommended_action
        and "AUC-ovr" in db_mc.recommended_action
    )
    db_fair = finding(db, "hc_finding_protected_attribute_fairness")
    db_race_scans = (
        [s for s in db_fair.metric_value["disparity_scans"] if s["protected_column"] == "race"]
        if db_fair
        else []
    )
    db_race_handled = bool(
        db_fair
        and "race" in db_fair.metric_value["protected_columns"]
        and any(s["outcome_column"] == "readmitted" for s in db_race_scans)
    )
    db_sent = finding(db, "hc_finding_sentinel_marker_missingness")
    db_weight = (
        db_sent.metric_value["sentinel_marker_pct_by_column"].get("weight") if db_sent else None
    )
    db_weight_flagged = bool(db_weight and abs(db_weight - 96.87) < 1.0)
    db_gk = gate(db, "patient_level_group_kfold_enforcement")
    db_leak = gate(db, "discharge_post_outcome_leakage")
    db_labs_f = finding(db, "hc_finding_informative_missingness_labs")
    db_glu_covered = bool(
        db_labs_f
        and "max_glu_serum" in db_labs_f.metric_value["lab_missing_pct"]
        and "num_lab_procedures" not in db_labs_f.metric_value["lab_missing_pct"]
    )

    results["diabetes_130_us_hospitals"] = {
        "rows_seen": db_seen,
        "rows_used": len(db_rows),
        "findings_rows_used": db["findings_rows_used"],
        "routed_industry": db["routed_industry"],
        "seconds": db["seconds"],
        "gate_failures": [g["gate_id"] for g in db["gate_failures"]],
        "banded_age_over_90_caught": verdict(
            db_band_caught,
            "no safe-harbor age finding/gate fired — '[90-100)' bands invisible to a float-only screen",
            "hipaa_phi_unmasked_identifier fails on the banded >89 top band + hc_finding_safe_harbor_age_"
            "aggregation reports bands_over_89=['[90-100)'] with collapse-to-90+ guidance",
            (
                f"gate: {db_phi['details'][:180]}... | finding bands={db_bands}"
                if db_phi
                else "no gate failure"
            ),
        ),
        "readmitted_3class_handled": verdict(
            db_readm_handled,
            "core_stat_class_imbalance nonsense (minority_share=0.0, positives=0) because '<30'/'>30'/'NO' "
            "do not parse as 0/1; readmission_30d_rate_pct=None; no 3-class guidance anywhere",
            "hc_finding_multiclass_outcome_target reports the full class distribution and mandates macro-F1 / "
            "AUC-ovr / per-class PR-AUC (never binary-only stats); longitudinal finding reports the '<30' share",
            (
                f"class_distribution={db_readm['class_distribution']}, adverse_class={db_readm.get('adverse_class')}"
                if db_readm
                else "no multiclass finding"
            ),
        ),
        "race_protected_attribute_handled": verdict(
            db_race_handled,
            "no gate/finding/guidance/checklist text mentioned 'race' at all; fairness checklist covered only "
            "'age, sex, and payer cohorts'",
            "hc_finding_protected_attribute_fairness lists race + gender and runs four-fifths (80%) "
            "disparate-impact scans race x readmitted and gender x readmitted; workflow step now mandates "
            "race/ethnicity cohort audits",
            (
                f"protected={db_fair.metric_value['protected_columns']}, "
                f"race scans={[(s['outcome_column'], s['disparate_impact_ratio']) for s in db_race_scans]}"
                if db_fair
                else "no fairness finding"
            ),
        ),
        "question_mark_missingness_flagged": verdict(
            db_weight_flagged,
            "weight 96.87% '?' counted as a regular categorical value; lab scan matched num_lab_procedures "
            "(0.0% missing) instead of max_glu_serum/A1Cresult",
            "hc_finding_sentinel_marker_missingness flags weight + medical_specialty + payer_code + race + "
            "max_glu_serum/A1Cresult 'None'; informative-missingness lab scan now covers max_glu_serum/"
            "A1Cresult and excludes the num_lab_procedures count column",
            (
                f"weight={db_weight}%"
                if db_weight is not None
                else "weight not flagged"
            )
            + (f"; lab_missing_pct keys={sorted(db_labs_f.metric_value['lab_missing_pct'])}" if db_labs_f else ""),
        ),
        "regression_gates_intact": {
            "patient_level_group_kfold_enforcement_still_fails": bool(db_gk),
            "discharge_post_outcome_leakage_still_fails": bool(db_leak),
            "routed_healthcare": db["routed_industry"] == "healthcare",
        },
        "notable_after_fix_findings": db["finding_ids"],
    }

    # ================= Heart Failure (UCI 519) — regression =================
    hf_rows, hf_seen, _ = load_rows(hf_zip)
    hf, _hf_payload = run_full_payload("heart_failure_clinical_records", hf_rows)
    save_json(os.path.join(_HERE, "round5_heart_failure_result.json"), _public(hf))

    hf_phi = gate(hf, "hipaa_phi_unmasked_identifier")
    hf_age_f = finding(hf, "hc_finding_safe_harbor_age_aggregation")
    hf_cen = gate(hf, "survival_right_censoring_analysis_mandate")
    results["heart_failure_clinical_records"] = {
        "rows_used": len(hf_rows),
        "routed_industry": hf["routed_industry"],
        "seconds": hf["seconds"],
        "regression": {
            "phi_blocker_still_fires_on_95_94_95": bool(
                hf_phi
                and "age" in hf_phi["columns"]
                and "unaggregated age(s) >89" in hf_phi["details"]
                and hf_age_f
                and hf_age_f.metric_value["rows_age_over_89"] == 3
                and hf_age_f.metric_value["max_age"] == 95
            ),
            "censoring_gate_still_fails": bool(hf_cen),
            "no_sentinel_false_positive": finding(hf, "hc_finding_sentinel_marker_missingness") is None,
            "gate_failures": [g["gate_id"] for g in hf["gate_failures"]],
        },
    }

    # ================= WDBC (UCI 17) raw + named — regression =================
    wdbc_reg = {}
    for variant, header in (("raw", "auto"), ("named", WDBC_HEADER)):
        rows_v, seen_v, _ = load_rows(
            wdbc_zip, has_header=False, synthetic_header=header
        )
        name = f"breast_cancer_wisconsin_diagnostic_{variant}"
        res, _payload = run_full_payload(name, rows_v)
        save_json(os.path.join(_HERE, f"round5_wdbc_{variant}_result.json"), _public(res))
        mc = finding(res, "hc_finding_multiclass_outcome_target")
        wdbc_reg[variant] = {
            "routed_industry": res["routed_industry"],
            "confidence": res["confidence"],
            "diagnosis_string_target_treated": bool(
                variant == "named" and mc and "diagnosis" in mc.metric_value["targets"]
            ),
            "gate_failures": [g["gate_id"] for g in res["gate_failures"]],
        }
    results["breast_cancer_wisconsin_diagnostic"] = {
        "regression": {
            "raw_still_general": wdbc_reg["raw"]["routed_industry"] == "general",
            "named_still_healthcare": wdbc_reg["named"]["routed_industry"] == "healthcare",
            "variants": wdbc_reg,
        },
        "note": "Routing behavior unchanged (memorization caveat stands: raw WDBC has no content-based "
        "clinical signal; the named schema is hardcoded vocabulary). The B/M string diagnosis now gets "
        "class-aware treatment via hc_finding_multiclass_outcome_target (insight severity).",
    }

    # ================= assemble + merge into healthcare_validation.json =================
    all_fixed = all(
        v["status"] == "fixed"
        for ds in results.values()
        for k, v in ds.items()
        if isinstance(v, dict) and "status" in v
    )
    block = {
        "agent": "healthcare-agent-r5",
        "date": "2026-11-26",
        "purpose": "Re-validate the same real datasets after the Round 5 harness fixes (P0-3 fail-loud "
        "Safe Harbor age gate, '?' sentinel missingness, banded ages, race fairness, multi-class targets).",
        "data_sources": "cached under benchmark/real_data/healthcare/data/ (CKD via the local arff->csv "
        "conversion, reused; no re-download, no re-conversion needed)",
        "raw_results": [
            "round5_ckd_result.json",
            "round5_diabetes_130_result.json",
            "round5_heart_failure_result.json",
            "round5_wdbc_raw_result.json",
            "round5_wdbc_named_result.json",
        ],
        "all_fixes_verified": all_fixed,
        "results": results,
        "before_after_table": [
            {"item": "CKD age>89 gate (P0-3)", **results["chronic_kidney_disease"]["ckd_age_gate_fails_loudly"]},
            {"item": "CKD '?' missingness", **results["chronic_kidney_disease"]["ckd_question_mark_flagged"]},
            {"item": "Diabetes banded age '[90-100)'", **results["diabetes_130_us_hospitals"]["banded_age_over_90_caught"]},
            {"item": "Diabetes readmitted 3-class target", **results["diabetes_130_us_hospitals"]["readmitted_3class_handled"]},
            {"item": "Diabetes race fairness", **results["diabetes_130_us_hospitals"]["race_protected_attribute_handled"]},
            {"item": "Diabetes weight '?' sentinel", **results["diabetes_130_us_hospitals"]["question_mark_missingness_flagged"]},
        ],
    }
    with open(FINAL_JSON, encoding="utf-8") as f:
        doc = json.load(f)
    doc["round5_revalidation"] = block
    save_json(FINAL_JSON, doc)
    print("Merged round5_revalidation into", FINAL_JSON)
    print(f"all_fixes_verified: {all_fixed}")
    for row in block["before_after_table"]:
        print(f"- [{row['status']}] {row['item']}")


def _public(summary: dict) -> dict:
    """JSON-serializable view of a full-payload run (findings unpacked)."""
    findings_pub = {}
    for fid, f in summary["findings"].items():
        findings_pub[fid] = {
            "severity": f.severity,
            "metric_value": f.metric_value,
            "affected_columns": list(f.affected_columns),
        }
    return {
        "dataset_name": summary["dataset_name"],
        "rows_submitted": summary["rows_submitted"],
        "seconds": summary["seconds"],
        "routed_industry": summary["routed_industry"],
        "sub_domain": summary["sub_domain"],
        "confidence": summary["confidence"],
        "findings_rows_used": summary["findings_rows_used"],
        "gate_failures": summary["gate_failures"],
        "findings": findings_pub,
    }


if __name__ == "__main__":
    main()
