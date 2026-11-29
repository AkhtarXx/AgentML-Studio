"""Give Me Some Credit (Kaggle 2011) cs-training.csv — REAL-DATA measurement.

Kaggle-only original; using the raw GitHub CSV mirror
(JLZml/Credit-Scoring-Data-Sets). 150,000 rows, 11 predictors + target
SeriousDlqin2yrs; first column is an unnamed row index.

Quirks under test:
- 96/98 delinquency-count sentinels in NumberOfTime30-59DaysPastDueNotWorse,
  NumberOfTimes90DaysLate, NumberOfTime60-89DaysPastDueNotWorse.
- ~6.7% SeriousDlqin2yrs positive rate.
- MonthlyIncome (~20%) and NumberOfDependents nulls.
- age==0 impossible values; RevolvingUtilizationOfUnsecuredLines extreme values.
"""
import csv
import os
from collections import Counter

from common import DATA_DIR, RESULTS_DIR, ensure_imports

runner = ensure_imports()

URL = (
    "https://raw.githubusercontent.com/JLZml/Credit-Scoring-Data-Sets/master/"
    "3.%20Kaggle/Give%20Me%20Some%20Credit/cs-training.csv"
)
LOCAL = f"{DATA_DIR}/gmsc_cs_training.csv"
NAME = "Give Me Some Credit Kaggle 2011 cs-training"


def full_file_stats():
    """Ground truth over ALL 150k rows (harness sees first 100k via runner cap)."""
    stats = Counter()
    util_gt = []
    age_lt18 = 0
    n = 0
    with open(LOCAL, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n += 1
            tgt = (row.get("SeriousDlqin2yrs") or "").strip()
            stats[f"target_{tgt}"] += 1
            for col in (
                "NumberOfTime30-59DaysPastDueNotWorse",
                "NumberOfTimes90DaysLate",
                "NumberOfTime60-89DaysPastDueNotWorse",
            ):
                v = (row.get(col) or "").strip()
                if v in ("96", "98"):
                    stats[f"sentinel_{col}_{v}"] += 1
            if (row.get("MonthlyIncome") or "").strip() == "":
                stats["monthly_income_null"] += 1
            if (row.get("NumberOfDependents") or "").strip() == "":
                stats["dependents_null"] += 1
            try:
                age = float(row.get("age") or "nan")
                if age < 18:
                    age_lt18 += 1
            except ValueError:
                pass
            try:
                util_gt.append(float(row["RevolvingUtilizationOfUnsecuredLines"]))
            except (ValueError, KeyError):
                pass
    util_gt.sort()
    return {
        "full_rows": n,
        "full_target_counts": {k: v for k, v in stats.items() if k.startswith("target_")},
        "full_positive_rate": stats.get("target_1", 0) / max(n, 1),
        "full_sentinel_counts": {k: v for k, v in stats.items() if k.startswith("sentinel_")},
        "full_monthly_income_nulls": stats.get("monthly_income_null", 0),
        "full_monthly_income_null_rate": stats.get("monthly_income_null", 0) / max(n, 1),
        "full_dependents_nulls": stats.get("dependents_null", 0),
        "full_age_under_18": age_lt18,
        "full_util_max": util_gt[-1] if util_gt else None,
        "full_util_over_1_5": sum(1 for v in util_gt if v > 1.5),
        "full_util_over_100": sum(1 for v in util_gt if v > 100),
    }


def main():
    if not os.path.exists(LOCAL):
        runner.download(URL, LOCAL)

    rows, total, member = runner.load_rows(LOCAL, has_header=True)
    res = runner.run_harness(NAME, rows)
    res.update(
        {
            "source_url": URL,
            "member_file": member,
            "rows_seen": total,
            "rows_used": len(rows),
            "expected_industry": "banking",
        }
    )
    print(f"[cs-training] rows_seen={total} rows_used={len(rows)}")
    print(
        f"  routed={res['routed_industry']} sub={res['sub_domain']} conf={res['confidence']} "
        f"gates_failed={len(res['gate_failures'])} findings={len(res['findings'])} seconds={res['seconds']}"
    )
    print(f"  findings_rows_used={res.get('findings_rows_used')}")
    for g in res["gate_failures"]:
        print(f"    GATE-FAIL {g['gate_id']} [{g['severity']}] cols={g['columns']}")
        print(f"      {g['details'][:200]}")
    for f in res["findings"]:
        print(f"    FINDING {f['finding_id']} [{f['severity']}] {f['title']}")
        print(f"      metric={f['metric']} value={f['value'][:150]}")

    gt_full = full_file_stats()

    # stats over the exact rows the harness saw (first 100k)
    n = len(rows)
    tgt = Counter(r["SeriousDlqin2yrs"] for r in rows)
    sent = Counter()
    for r in rows:
        for col in (
            "NumberOfTime30-59DaysPastDueNotWorse",
            "NumberOfTimes90DaysLate",
            "NumberOfTime60-89DaysPastDueNotWorse",
        ):
            if str(r.get(col)).strip() in ("96", "98"):
                sent[col] += 1
    gt_used = {
        "used_rows": n,
        "used_positive_rate": tgt.get("1", 0) / max(n, 1),
        "used_target_counts": dict(tgt),
        "used_sentinel_counts": dict(sent),
        "used_monthly_income_nulls": sum(1 for r in rows if r.get("MonthlyIncome") is None),
        "used_unnamed_first_column": (rows[0] and "" in rows[0]) or None,
    }
    print(f"[ground truth used] {gt_used}")
    print(f"[ground truth full] {gt_full}")

    out = {
        "dataset": "Give Me Some Credit (Kaggle 2011) cs-training.csv, GitHub mirror",
        "expected_industry": "banking",
        "variants": [res],
        "ground_truth": {"rows_harness_saw": gt_used, "full_file": gt_full},
    }
    path = runner.save_json(f"{RESULTS_DIR}/gmsc.json", out)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
