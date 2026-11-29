"""Bank Marketing (UCI 222) — REAL-DATA measurement, bank-additional-full.csv.

The UCI zip is a ZIP-OF-ZIPS (bank.zip + bank-additional.zip inside), which
the shared runner's single-level zip opener cannot open — we extract the
nested member manually (recorded honestly as a runner limitation, not fixed).

Quirks under test:
- `duration` is POST-OUTCOME leakage (only known after the call ends).
- ~11% 'yes' target imbalance.
- pdays=999 sentinel ("not previously contacted").
- Routing: banking vs ecommerce/marketing (name says "marketing").
"""
import io
import os
import zipfile
from collections import Counter

from common import DATA_DIR, RESULTS_DIR, ensure_imports

runner = ensure_imports()

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
OUTER = f"{DATA_DIR}/bank_marketing.zip"
INNER = f"{DATA_DIR}/bank-additional.zip"
CSV_PATH = f"{DATA_DIR}/bank-additional-full.csv"
NAME = "Bank Marketing UCI 222 bank-additional-full"

# Honest record of the runner limitation this dataset exposes.
RUNNER_NOTES = [
    "UCI 222 outer zip is a zip-of-zips (members: bank.zip, bank-additional.zip); "
    "runner._open_maybe_zip only opens one zip level and would raise "
    "'zip has no csv/txt/data member' — nested extraction done manually in this script.",
    "bank-additional-full.csv is semicolon-delimited; runner delimiter sniffing does not "
    "know ';' and would fall back to whitespace mode (1 giant column) — delimiter=';' passed explicitly.",
]


def extract_nested():
    if os.path.exists(CSV_PATH):
        return
    if not os.path.exists(OUTER):
        runner.download(URL, OUTER)
    with zipfile.ZipFile(OUTER) as zf:
        zf.extract("bank-additional.zip", DATA_DIR)
    with zipfile.ZipFile(INNER) as zf:
        member = "bank-additional/bank-additional-full.csv"
        with zf.open(member) as src, open(CSV_PATH, "wb") as dst:
            dst.write(src.read())


def main():
    extract_nested()

    rows, total, member = runner.load_rows(CSV_PATH, delimiter=";", has_header=True)
    res = runner.run_harness(NAME, rows)
    res.update(
        {
            "source_url": URL,
            "member_file": f"{member} (manually extracted from nested bank-additional.zip)",
            "rows_seen": total,
            "rows_used": len(rows),
            "expected_industry": "banking",
            "runner_notes": RUNNER_NOTES,
        }
    )
    print(f"[bank-additional-full] rows_seen={total} used={len(rows)}")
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

    # ---- Ground truth for quirk adjudication (over the same rows the harness saw) ----
    y = Counter(r["y"] for r in rows)
    n = len(rows)
    pdays_vals = Counter(r["pdays"] for r in rows)
    n999 = pdays_vals.get("999", 0)
    dur = [float(r["duration"]) for r in rows if r["duration"] not in (None, "")]
    gt = {
        "y_counts": dict(y),
        "yes_rate": y.get("yes", 0) / n,
        "pdays_999_count": n999,
        "pdays_999_share": n999 / n,
        "pdays_distinct_real_values": len([k for k in pdays_vals if k != "999"]),
        "duration_min": min(dur),
        "duration_max": max(dur),
        "duration_mean": sum(dur) / len(dur),
        "note_duration_leakage": (
            "UCI documents: 'this attribute highly affects the output target; "
            "duration should be discarded if the intention is a realistic predictive model' "
            "- known only AFTER the call ends (post-outcome leakage)."
        ),
    }
    print(f"[ground truth] {gt}")

    out = {
        "dataset": "Bank Marketing (UCI 222) bank-additional-full.csv",
        "expected_industry": "banking",
        "variants": [res],
        "ground_truth": gt,
    }
    path = runner.save_json(f"{RESULTS_DIR}/bank_marketing.json", out)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
