"""Taiwan Default of Credit Card Clients (UCI 350) — REAL-DATA measurement.

UCI original is .xls (stdlib cannot parse); using the raw GitHub CSV mirror
(amirshnll/default-of-credit-card-clients-classification, which is the
UCI_Credit_Card.csv layout with an X1..X23,Y coded header).

TWO variants (name-dependence dimension):
- A: native mirror header (ID, X1..X23, Y) — generic coded names.
- B: documented descriptive schema (LIMIT_BAL, SEX, EDUCATION, ..., PAY_0..PAY_6,
     BILL_AMT1-6, PAY_AMT1-6, default_payment_next_month).

Quirks under test: PAY_0..BILL_AMT6 coded schema, 22% default rate, LIMIT_BAL,
negative BILL_AMT credit balances, undocumented EDUCATION (0,4,5,6) /
MARRIAGE (0) codes, PAY_* -2/-1 pay-duly codes, fair-lending SEX column.
"""
import csv
import os

from common import DATA_DIR, RESULTS_DIR, ensure_imports

runner = ensure_imports()

URL = "https://raw.githubusercontent.com/amirshnll/default-of-credit-card-clients-classification/master/dataset.csv"
NATIVE = f"{DATA_DIR}/taiwan_default.csv"
DOC_PATH = f"{DATA_DIR}/taiwan_default_documented.csv"
NAME = "Taiwan Default of Credit Card Clients UCI 350"

DOC_HEADER = (
    "ID,LIMIT_BAL,SEX,EDUCATION,MARRIAGE,AGE,PAY_0,PAY_2,PAY_3,PAY_4,PAY_5,PAY_6,"
    "BILL_AMT1,BILL_AMT2,BILL_AMT3,BILL_AMT4,BILL_AMT5,BILL_AMT6,"
    "PAY_AMT1,PAY_AMT2,PAY_AMT3,PAY_AMT4,PAY_AMT5,PAY_AMT6,default_payment_next_month"
)


def write_documented():
    """Copy native CSV, replacing the X-coded header with documented names."""
    if os.path.exists(DOC_PATH):
        return
    with open(NATIVE, "r", encoding="utf-8", newline="") as src, open(
        DOC_PATH, "w", encoding="utf-8", newline=""
    ) as dst:
        dst.write(DOC_HEADER + "\n")
        for i, line in enumerate(src):
            if i == 0:
                continue  # drop X-coded header
            dst.write(line)


def summarize(res, label, total):
    print(f"[{label}] rows_seen={total} used={res['rows_submitted']}")
    print(
        f"  routed={res['routed_industry']} sub={res['sub_domain']} conf={res['confidence']} "
        f"gates_failed={len(res['gate_failures'])} findings={len(res['findings'])} seconds={res['seconds']}"
    )
    for g in res["gate_failures"]:
        print(f"    GATE-FAIL {g['gate_id']} [{g['severity']}] cols={g['columns']}")
        print(f"      {g['details'][:200]}")
    for f in res["findings"]:
        print(f"    FINDING {f['finding_id']} [{f['severity']}] {f['title']}")
        print(f"      metric={f['metric']} value={f['value'][:150]}")


def main():
    if not os.path.exists(NATIVE):
        runner.download(URL, NATIVE)
    write_documented()

    # ---- Variant A: native X-coded header ----
    rows_a, total_a, _ = runner.load_rows(NATIVE, has_header=True)
    res_a = runner.run_harness(NAME, rows_a)
    res_a.update(
        {
            "variant": "native_x_coded_header",
            "source_url": URL,
            "rows_seen": total_a,
            "rows_used": len(rows_a),
            "expected_industry": "banking",
        }
    )
    summarize(res_a, "A native X-coded header", total_a)

    # ---- Variant B: documented descriptive schema ----
    rows_b, total_b, _ = runner.load_rows(DOC_PATH, has_header=True)
    res_b = runner.run_harness(NAME, rows_b)
    res_b.update(
        {
            "variant": "documented_schema",
            "source_url": URL,
            "rows_seen": total_b,
            "rows_used": len(rows_b),
            "expected_industry": "banking",
        }
    )
    summarize(res_b, "B documented schema", total_b)

    # ---- Ground truth (over the same rows the harness saw) ----
    n = len(rows_b)
    ycnt = {}
    for r in rows_b:
        v = r["default_payment_next_month"]
        ycnt[v] = ycnt.get(v, 0) + 1
    pay0 = {}
    edu = {}
    for r in rows_b:
        pay0[r["PAY_0"]] = pay0.get(r["PAY_0"], 0) + 1
        edu[r["EDUCATION"]] = edu.get(r["EDUCATION"], 0) + 1
    neg_bill = sum(1 for r in rows_b if float(r["BILL_AMT1"]) < 0)
    marriage0 = sum(1 for r in rows_b if r["MARRIAGE"] == "0")
    gt = {
        "rows": n,
        "default_rate": ycnt.get("1", 0) / n,
        "default_counts": ycnt,
        "PAY_0_counts": {str(k): v for k, v in sorted(pay0.items(), key=lambda kv: str(kv[0]))},
        "EDUCATION_counts": edu,
        "MARRIAGE_0_count": marriage0,
        "negative_BILL_AMT1_count": neg_bill,
        "LIMIT_BAL_min": min(float(r["LIMIT_BAL"]) for r in rows_b),
        "LIMIT_BAL_max": max(float(r["LIMIT_BAL"]) for r in rows_b),
        "AGE_min": min(int(r["AGE"]) for r in rows_b),
        "AGE_max": max(int(r["AGE"]) for r in rows_b),
        "notes": [
            "PAY_* columns use -2/-1 pay-duly/no-consumption codes and 1..8 delay months (PAY_0 naming quirk: series is PAY_0,PAY_2..PAY_6 with no PAY_1).",
            "EDUCATION has undocumented codes 0,4,5,6; MARRIAGE has undocumented code 0 (UCI documents only 1..4 / 1..3).",
            "BILL_AMT* can be negative (credit balance) - BNK-GATE-02 non-negative gate semantics under test.",
        ],
    }
    print(f"[ground truth] {gt}")

    out = {
        "dataset": "Taiwan Default of Credit Card Clients (UCI 350, GitHub CSV mirror)",
        "expected_industry": "banking",
        "variants": [res_a, res_b],
        "ground_truth": gt,
    }
    path = runner.save_json(f"{RESULTS_DIR}/taiwan_default.json", out)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
