"""German Credit (UCI 144) — REAL-DATA measurement, TWO variants.

Variant A: raw headerless, auto-named columns (col_1..col_21).
Variant B: headerless, synthetic header with the documented StatLog schema.

Also records: the runner's header-sniffer behavior on german.data (does it
mistake the first data row for a header?), and ground-truth stats for
quirk adjudication (class coding 1=good/2=bad, 70/30 split, protected cols).
"""
import os
from collections import Counter

from common import DATA_DIR, GERMAN_SCHEMA, RESULTS_DIR, ensure_imports

runner = ensure_imports()

URL = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
LOCAL = f"{DATA_DIR}/german_credit.zip"
NAME = "German Credit Statlog UCI 144"  # identical for both variants (name held constant)


def main():
    if not os.path.exists(LOCAL):
        runner.download(URL, LOCAL)

    # ---- Variant A: raw headerless, auto-named ----
    rows_a, total_a, member = runner.load_rows(LOCAL, has_header=False, synthetic_header="auto")
    res_a = runner.run_harness(NAME, rows_a)
    res_a.update(
        {
            "variant": "raw_auto_named",
            "source_url": URL,
            "member_file": member,
            "rows_seen": total_a,
            "rows_used": len(rows_a),
            "expected_industry": "banking",
        }
    )
    print(f"[A raw auto-named] member={member} rows_seen={total_a} used={len(rows_a)}")
    print(
        f"  routed={res_a['routed_industry']} sub={res_a['sub_domain']} "
        f"conf={res_a['confidence']} gates_failed={len(res_a['gate_failures'])} "
        f"findings={len(res_a['findings'])} seconds={res_a['seconds']}"
    )

    # ---- Variant B: documented schema names ----
    rows_b, total_b, member_b = runner.load_rows(LOCAL, has_header=False, synthetic_header=GERMAN_SCHEMA)
    res_b = runner.run_harness(NAME, rows_b)
    res_b.update(
        {
            "variant": "documented_schema",
            "source_url": URL,
            "member_file": member_b,
            "rows_seen": total_b,
            "rows_used": len(rows_b),
            "expected_industry": "banking",
        }
    )
    print(f"[B documented schema] rows_seen={total_b} used={len(rows_b)}")
    print(
        f"  routed={res_b['routed_industry']} sub={res_b['sub_domain']} "
        f"conf={res_b['confidence']} gates_failed={len(res_b['gate_failures'])} "
        f"findings={len(res_b['findings'])} seconds={res_b['seconds']}"
    )
    for g in res_b["gate_failures"]:
        print(f"    GATE-FAIL {g['gate_id']} [{g['severity']}] cols={g['columns']}")
        print(f"      {g['details'][:200]}")
    for f in res_b["findings"]:
        print(f"    FINDING {f['finding_id']} [{f['severity']}] {f['title']}")
        print(f"      metric={f['metric']} value={f['value'][:150]}")

    # ---- Runner header-sniffer check (measurement of the shared runner itself) ----
    _, total_sniff, _ = runner.load_rows(LOCAL)  # has_header=None => sniffer decides
    sniff_rows, total_sniff2, _ = runner.load_rows(LOCAL)
    sniff_header_eats_data = total_sniff != total_a
    print(
        f"[sniff check] has_header=None -> sees {total_sniff} rows "
        f"(vs {total_a} when forced headerless) => sniffer treats first data row as header: {sniff_header_eats_data}"
    )

    # ---- Ground truth for quirk adjudication ----
    cls = Counter(r["class"] for r in rows_b)
    gt = {
        "class_counts": dict(cls),
        "bad_rate_if_2_is_bad": cls.get("2", 0) / max(sum(cls.values()), 1),
        "personal_status_sex_counts": dict(Counter(r["personal_status_sex"] for r in rows_b)),
        "foreign_worker_counts": dict(Counter(r["foreign_worker"] for r in rows_b)),
        "runner_sniffer_eats_first_data_row": sniff_header_eats_data,
        "runner_sniffer_rows_seen": total_sniff,
    }
    print(f"[ground truth] {gt}")

    out = {
        "dataset": "German Credit (UCI 144)",
        "expected_industry": "banking",
        "variants": [res_a, res_b],
        "ground_truth": gt,
    }
    path = runner.save_json(f"{RESULTS_DIR}/german_credit.json", out)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
