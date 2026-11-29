"""Run the REAL-DATA harness measurement for one HR dataset variant.

Usage: python benchmark/real_data/hr/run_dataset.py <ibm|adult_raw|adult_named|absenteeism>
Saves the full runner dict to benchmark/real_data/hr/results_<key>.json
MEASUREMENT ONLY — never mutates harness state.
"""
import json
import sys

sys.path.insert(0, ".")
from benchmark.real_data.runner import run_full, save_json

ADULT_HEADER = (
    "age,workclass,fnlwgt,education,education_num,marital_status,occupation,"
    "relationship,race,sex,capital_gain,capital_loss,hours_per_week,native_country,income"
)

CONFIGS = {
    "ibm": dict(
        dataset_name="ibm_hr_employee_attrition",
        url="https://raw.githubusercontent.com/dasarpai/DAI-Datasets/main/WA_Fn-UseC_-HR-Employee-Attrition.csv",
        local_path="benchmark/real_data/hr/ibm_attrition.csv",
        expected_industry="hr",
        expected_notes=[
            "Attrition binary target ~16.1% positive (237/1470)",
            "Constant columns EmployeeCount=1, StandardHours=80, Over18=Y",
            "EmployeeNumber surrogate ID (1470 unique of 1470)",
            "OverTime key attrition driver",
            "Age protected attribute (fairness guidance)",
            "UTF-8 BOM glued onto first header name (\\ufeffAge)",
        ],
    ),
    "adult_raw": dict(
        dataset_name="uci_adult_income_raw",
        url="https://archive.ics.uci.edu/static/public/2/adult.zip",
        local_path="benchmark/real_data/hr/adult.zip",
        expected_industry="hr|banking|general (record honestly)",
        has_header=False,
        synthetic_header=None,
        expected_notes=[
            "32,561 data rows + trailing blank line (loader emits empty artifact row)",
            "'?' missing strings in workclass/occupation/native_country",
            "income binary target ~24.1% >50K",
            "race/sex protected attributes",
            "fnlwgt population-weight oddity column",
            "capital_gain/loss ~92-95% zeros",
            "leading-space tokens (' >50K', ' Male')",
        ],
    ),
    "adult_named": dict(
        dataset_name="uci_adult_income_named",
        url="https://archive.ics.uci.edu/static/public/2/adult.zip",
        local_path="benchmark/real_data/hr/adult.zip",
        expected_industry="hr|banking|general (record honestly)",
        has_header=False,
        synthetic_header=ADULT_HEADER,
        expected_notes=[
            "Same file, synthetic semantic header applied",
            "race/sex protected attributes -> EEOC / fair-lending machinery?",
            "fnlwgt oddity; education/education_num redundancy",
            "income target ~24.1% positive",
        ],
    ),
    "absenteeism": dict(
        dataset_name="uci_absenteeism_at_work",
        url="https://archive.ics.uci.edu/static/public/445/absenteeism+at+work.zip",
        local_path="benchmark/real_data/hr/absenteeism.zip",
        expected_industry="hr",
        delimiter=";",
        expected_notes=[
            "ID column is a 36-unique entity panel key (740 rows), not a row key",
            "Absenteeism time in hours right-skewed target (5.9% zeros, max 120h)",
            "34 exact duplicate rows (~4.6%)",
            "'Hit target' = performance KPI naming quirk",
            "'Work load Average/day ' trailing-space header (loader strips)",
            "semicolon-delimited CSV inside zip",
        ],
    ),
}


def main() -> None:
    key = sys.argv[1]
    cfg = CONFIGS[key]
    result = run_full(**cfg)
    out = save_json(f"benchmark/real_data/hr/results_{key}.json", result)
    print(f"saved {out}")
    # compact console summary
    print(json.dumps(
        {
            "dataset_name": result["dataset_name"],
            "seconds": result["seconds"],
            "rows_seen": result["rows_seen"],
            "rows_used": result["rows_used"],
            "routed_industry": result["routed_industry"],
            "routing_decision_industry": result["routing_decision_industry"],
            "sub_domain": result["sub_domain"],
            "confidence": result["confidence"],
            "row_count_in_profile": result["row_count_in_profile"],
            "column_count": result["column_count"],
            "findings_rows_used": result["findings_rows_used"],
            "gate_failures": len(result["gate_failures"]),
            "n_findings": len(result["findings"]),
            "what_to_ignore": result["what_to_ignore_matched"],
        },
        indent=1,
    ))
    print("findings:")
    for f in result["findings"]:
        print(f"  [{f['severity']}] {f['finding_id']} :: {f['title']} :: {f['metric']}={f['value'][:90]}")
    print("gate failures:")
    for g in result["gate_failures"]:
        print(f"  [{g['severity']}] {g['gate_id']} :: {g['details'][:110]} :: cols={g['columns']}")


if __name__ == "__main__":
    main()
