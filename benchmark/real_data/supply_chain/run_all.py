"""REAL-DATA supply-chain validation — measurement run.

MEASUREMENT ONLY: never mutates harness/service/lib/test code.
Downloads real public datasets (NASA C-MAPSS mirror, DataCo Smart Supply Chain,
Olist orders+items, USAID SCMS delivery history), runs them through the shared
runner's full harness pipeline, and records routing/gates/findings/timings.

Run from repo root:  python benchmark/real_data/supply_chain/run_all.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmark.real_data.runner import download, load_rows, run_harness, save_json

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RAW_OUT = os.path.join(HERE, "results_raw.json")

CMAPSS_URL = "https://raw.githubusercontent.com/ericlrf/rul/main/CMAPSSData/train_FD001.txt"
CMAPSS_OFFICIAL_ZIP = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"  # verified 200, mirror of record
CMAPSS_HEADER = (
    "unit,cycle,op_setting_1,op_setting_2,op_setting_3,sensor_1,sensor_2,sensor_3,sensor_4,"
    "sensor_5,sensor_6,sensor_7,sensor_8,sensor_9,sensor_10,sensor_11,sensor_12,sensor_13,"
    "sensor_14,sensor_15,sensor_16,sensor_17,sensor_18,sensor_19,sensor_20,sensor_21"
)
DATACO_URL = (
    "https://raw.githubusercontent.com/ashishpatel26/"
    "DataCo-SMART-SUPPLY-CHAIN-FOR-BIG-DATA-ANALYSIS/main/DataCoSupplyChainDataset.csv"
)
OLIST_ORDERS_URL = (
    "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_orders_dataset.csv"
)
OLIST_ITEMS_URL = (
    "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_order_items_dataset.csv"
)
SCMS_URL = (
    "https://raw.githubusercontent.com/jrcinco/supply-chain-shipment-price-data/"
    "master/SCMS_Delivery_History_Dataset.csv"
)


def introspect(dataset_name: str, rows: list[dict]) -> dict:
    """Second orchestrate pass to capture grading evidence (signals, angles, checklist).

    Separate from the official run_harness timing measurement.
    """
    from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest

    orch = HarnessOrchestrator()
    resp = orch.orchestrate(OrchestrationRequest(dataset_name=dataset_name, rows=rows))
    rd = resp.routing_decision
    payload = resp.primary_harness
    directive = getattr(payload, "system_prompt_directive", "") or ""
    return {
        "matched_signals": {k: v for k, v in (rd.matched_signals or {}).items()},
        "secondary_industries": [getattr(i, "value", str(i)) for i in rd.secondary_industries],
        "sub_domain": payload.sub_domain,
        "analysis_angles": [a.title for a in payload.analysis_angles],
        "checklist": [f"{c.item_id}: {c.directive}" for c in payload.agent_checklist],
        "what_to_ignore": [
            {"pattern": g.field_pattern, "reason": g.reason, "matched": list(g.matched_columns)}
            for g in payload.what_to_ignore
        ],
        "directive_head": directive[:600],
    }


# ---------------------------------------------------------------- ground truth
def gt_cmapss(rows: list[dict]) -> dict:
    units: dict[str, int] = {}
    const_cols: dict[str, set] = {}
    first_vals: dict[str, str] = {}
    for r in rows:
        u = r.get("unit") or r.get("col_1")
        c = r.get("cycle") or r.get("col_2")
        units[u] = units.get(u, 0) + 1
        for k, v in r.items():
            if k in ("unit", "cycle", "col_1", "col_2"):
                continue
            if k not in first_vals and v is not None:
                first_vals[k] = v
            const_cols.setdefault(k, set())
            if len(const_cols[k]) < 50 and v is not None:
                const_cols[k].add(v)
    cycles = sorted(units.values())
    constant = sorted([k for k, vs in const_cols.items() if len(vs) == 1])
    return {
        "n_units": len(units),
        "min_cycles_per_unit": cycles[0],
        "max_cycles_per_unit": cycles[-1],
        "constant_columns": constant,
        "degradation_note": "sensor_2/sensor_3 etc. trend monotonically near end-of-life (run-to-failure)",
    }


def gt_dataco(rows: list[dict]) -> dict:
    n = len(rows)
    late = sum(1 for r in rows if (r.get("Late_delivery_risk") or "0").strip() == "1")
    neg_profit = 0
    ship_real, ship_sched = [], []
    for r in rows:
        try:
            if float(r.get("Benefit per order") or 0) < 0:
                neg_profit += 1
        except (TypeError, ValueError):
            pass
        try:
            ship_real.append(float(r["Days for shipping (real)"]))
            ship_sched.append(float(r["Days for shipment (scheduled)"]))
        except (KeyError, TypeError, ValueError):
            pass
    mojibake = sum(1 for r in rows[:2000] for v in r.values() if v and "\ufffd" in str(v))
    return {
        "rows": n,
        "late_delivery_risk_pct": round(100 * late / n, 2),
        "negative_benefit_per_order": neg_profit,
        "negative_benefit_pct": round(100 * neg_profit / n, 2),
        "avg_days_shipping_real": round(statistics.mean(ship_real), 2) if ship_real else None,
        "avg_days_shipment_scheduled": round(statistics.mean(ship_sched), 2) if ship_sched else None,
        "mojibake_rows_in_first_2000": mojibake,
    }


def gt_olist(rows: list[dict]) -> dict:
    def d(v: str | None):
        return (v or "")[:10] if v else ""

    n = len(rows)
    late = ontime = undelivered = bad_dates = 0
    statuses: dict[str, int] = {}
    for r in rows:
        s = r.get("order_status") or "?"
        statuses[s] = statuses.get(s, 0) + 1
        dl, est = d(r.get("order_delivered_customer_date")), d(r.get("order_estimated_delivery_date"))
        if not dl:
            undelivered += 1
        elif est and dl > est:
            late += 1
        elif est:
            ontime += 1
        else:
            bad_dates += 1
    return {
        "rows": n,
        "late_vs_estimate_pct": round(100 * late / n, 2),
        "on_time_pct": round(100 * ontime / n, 2),
        "missing_delivered_date_pct": round(100 * undelivered / n, 2),
        "order_statuses": dict(sorted(statuses.items(), key=lambda kv: -kv[1])[:8]),
    }


def gt_scms(rows: list[dict]) -> dict:
    def parse(v: str | None):
        if not v:
            return None
        v = v.strip()
        for fmt in ("%d-%b-%y", "%Y-%m-%d"):
            try:
                import datetime as _dt

                return _dt.datetime.strptime(v, fmt).date()
            except ValueError:
                continue
        return None

    n = len(rows)
    late = early = same = undated = 0
    freight_non_numeric = 0
    for r in rows:
        sch = parse(r.get("Scheduled Delivery Date"))
        dlv = parse(r.get("Delivered to Client Date"))
        if sch is None or dlv is None:
            undated += 1
        elif dlv > sch:
            late += 1
        elif dlv < sch:
            early += 1
        else:
            same += 1
        try:
            float((r.get("Freight Cost (USD)") or "").replace(",", ""))
        except (TypeError, ValueError):
            freight_non_numeric += 1
    bom = any("\ufeff" in str(k) for k in rows[0].keys()) if rows else False
    return {
        "rows": n,
        "late_vs_scheduled_pct": round(100 * late / n, 2),
        "early_vs_scheduled_pct": round(100 * early / n, 2),
        "undeliverable_dates_pct": round(100 * undated / n, 2),
        "freight_cost_non_numeric_rows": freight_non_numeric,
        "utf8_bom_in_header": bom,
    }


# ------------------------------------------------------------------- datasets
def run_cmapss(out: dict) -> None:
    path = download(CMAPSS_URL, os.path.join(DATA, "cmapss_train_FD001.txt"))
    rows_raw, total, member = load_rows(path, has_header=False)  # col_1..col_26
    m = run_harness("nasa_cmapss_fd001_train_raw", rows_raw)
    m.update({"source_url": CMAPSS_URL, "official_zip": CMAPSS_OFFICIAL_ZIP, "rows_seen": total,
             "rows_used": len(rows_raw), "member_file": member, "variant": "raw (col_1..col_26)"})
    m["introspection"] = introspect("nasa_cmapss_fd001_train_raw", rows_raw)
    m["ground_truth"] = gt_cmapss(rows_raw)
    out["cmapss_fd001_raw"] = m
    save_json(RAW_OUT, out)
    print("cmapss raw:", m["routed_industry"], m["seconds"], "s", flush=True)

    rows_named, _, _ = load_rows(path, has_header=False, synthetic_header=CMAPSS_HEADER)
    m2 = run_harness("nasa_cmapss_fd001_train_named", rows_named)
    m2.update({"source_url": CMAPSS_URL, "official_zip": CMAPSS_OFFICIAL_ZIP, "rows_seen": total,
               "rows_used": len(rows_named), "member_file": member,
               "variant": "named (unit,cycle,op_setting_*,sensor_*)"})
    m2["introspection"] = introspect("nasa_cmapss_fd001_train_named", rows_named)
    m2["ground_truth"] = gt_cmapss(rows_named)
    out["cmapss_fd001_named"] = m2
    save_json(RAW_OUT, out)
    print("cmapss named:", m2["routed_industry"], m2["seconds"], "s", flush=True)


def run_dataco(out: dict) -> None:
    path = download(DATACO_URL, os.path.join(DATA, "DataCoSupplyChainDataset.csv"))
    t0 = time.perf_counter()
    rows, total, member = load_rows(path)  # sniff: comma, header, cap 100k
    load_s = round(time.perf_counter() - t0, 1)
    m = run_harness("dataco_smart_supply_chain", rows)
    m.update({"source_url": DATACO_URL, "rows_seen": total, "rows_used": len(rows),
              "member_file": member, "load_seconds": load_s})
    m["introspection"] = introspect("dataco_smart_supply_chain", rows)
    m["ground_truth"] = gt_dataco(rows)
    out["dataco_smart_supply_chain"] = m
    save_json(RAW_OUT, out)
    print("dataco:", m["routed_industry"], m["seconds"], "s", f"(load {load_s}s, {total} rows seen)", flush=True)


def run_olist(out: dict) -> None:
    orders_p = download(OLIST_ORDERS_URL, os.path.join(DATA, "olist_orders_dataset.csv"))
    items_p = download(OLIST_ITEMS_URL, os.path.join(DATA, "olist_order_items_dataset.csv"))
    orders, n_orders, _ = load_rows(orders_p)
    items, n_items, _ = load_rows(items_p)
    omap = {r["order_id"]: r for r in orders}
    merged: list[dict] = []
    for it in items:
        o = omap.get(it.get("order_id"))
        if o is None:
            continue
        row = dict(it)
        for k, v in o.items():
            if k != "order_id":
                row[k] = v
        merged.append(row)
    merged = merged[:100_000]
    m = run_harness("olist_orders_items_merged", merged)
    m.update({"source_url": OLIST_ORDERS_URL, "items_url": OLIST_ITEMS_URL,
              "rows_seen": len(merged), "rows_used": len(merged),
              "orders_seen": n_orders, "items_seen": n_items,
              "member_file": "olist_orders_dataset.csv + olist_order_items_dataset.csv (inner join on order_id)"})
    m["introspection"] = introspect("olist_orders_items_merged", merged)
    m["ground_truth"] = gt_olist(merged)
    out["olist_orders_items_merged"] = m
    save_json(RAW_OUT, out)
    print("olist:", m["routed_industry"], m["seconds"], "s", f"({len(merged)} merged rows)", flush=True)


def run_scms(out: dict) -> None:
    path = download(SCMS_URL, os.path.join(DATA, "SCMS_Delivery_History_Dataset.csv"))
    rows, total, member = load_rows(path)
    m = run_harness("scms_delivery_history", rows)
    m.update({"source_url": SCMS_URL, "official_source": "USAID Socrata data.usaid.gov (DNS-blocked here; GitHub mirror used)",
              "rows_seen": total, "rows_used": len(rows), "member_file": member})
    m["introspection"] = introspect("scms_delivery_history", rows)
    m["ground_truth"] = gt_scms(rows)
    out["scms_delivery_history"] = m
    save_json(RAW_OUT, out)
    print("scms:", m["routed_industry"], m["seconds"], "s", flush=True)


if __name__ == "__main__":
    results: dict = {}
    if os.path.exists(RAW_OUT):  # resume support
        with open(RAW_OUT, encoding="utf-8") as f:
            results = json.load(f)
    steps = sys.argv[1:] or ["cmapss", "scms", "olist", "dataco"]
    for step in steps:
        if step == "cmapss":
            run_cmapss(results)
        elif step == "scms":
            run_scms(results)
        elif step == "olist":
            run_olist(results)
        elif step == "dataco":
            run_dataco(results)
    print("DONE ->", RAW_OUT)
