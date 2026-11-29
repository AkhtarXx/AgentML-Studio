"""Round-5 REAL-DATA revalidation (supply-chain harness fixes).

Re-runs the 5 real datasets (C-MAPSS raw + named, DataCo, Olist merged, USAID
SCMS) through the shared pipeline after the Round-5 fixes:

  P0-2  no-fabrication invariant (anonymous col_N schemas must not claim
        matched guidance columns),
  R5-2  value-sniffed amount detection (duplicate + Benford scans when no
        name-token amount column exists),
  R5-3  natural-language header normalization (DataCo/SCMS Title Case
        headers now score and fire OTIF findings),
  R5-4  SCMS must route supply_chain (router context boost + harness
        affinity complement).

Uses the CACHED downloads in benchmark/real_data/supply_chain/data/ when
present (byte-identical to the pinned URLs; re-downloads only if missing).
Writes a `round5_revalidation` block into
benchmark/real_data/supply_chain_validation.json.

Run from repo root:  python benchmark/real_data/supply_chain/round5_revalidate.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmark.real_data.runner import download, load_rows, save_json  # noqa: E402
from benchmark.real_data.supply_chain.run_all import (  # noqa: E402
    CMAPSS_HEADER,
    CMAPSS_URL,
    DATACO_URL,
    OLIST_ITEMS_URL,
    OLIST_ORDERS_URL,
    SCMS_URL,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
VALIDATION_JSON = os.path.join(os.path.dirname(HERE), "supply_chain_validation.json")

_MATCHED_RE = re.compile(r"\(Matched: ((?:`[^`]+`(?:, )?)+)\)")


def _cached(local_name: str, url: str) -> str:
    """Use the cached download when present; else fetch from the pinned URL."""
    path = os.path.join(DATA, local_name)
    if not os.path.exists(path):
        download(url, path)
    return path


def _fabrication_check(payload, dataset_name: str) -> dict:
    """P0-2 checker: every 'Matched:' segment in the directive must only name
    columns that exist in the dataset, and every guidance matched_columns list
    must be a subset of the dataset columns (anonymous col_N schemas must have
    NO matched columns at all)."""
    directive = getattr(payload, "system_prompt_directive", "") or ""
    profile = payload.dataset_profile
    ds_cols = {c.name for c in profile.columns}
    anonymous = all(re.fullmatch(r"col_\d+", c) for c in ds_cols) if ds_cols else False

    fabricated: list[str] = []
    for seg in _MATCHED_RE.findall(directive):
        for col in re.findall(r"`([^`]+)`", seg):
            if col not in ds_cols:
                fabricated.append(col)
    guidance_violations: list[str] = []
    for fg in [*payload.what_is_critical, *payload.what_to_ignore]:
        for c in fg.matched_columns:
            if c not in ds_cols:
                guidance_violations.append(c)
    anonymous_matched = []
    if anonymous:
        anonymous_matched = [
            c for fg in (*payload.what_is_critical, *payload.what_to_ignore) for c in fg.matched_columns
        ]
    return {
        "dataset": dataset_name,
        "is_anonymous_col_n_schema": anonymous,
        "directive_lists_nonexistent_columns": sorted(set(fabricated)),
        "guidance_lists_nonexistent_columns": sorted(set(guidance_violations)),
        "anonymous_schema_matched_columns": anonymous_matched,
        "fabrication_eliminated": not fabricated and not guidance_violations and not anonymous_matched,
        "honest_no_column_form_present": "_(pattern match)_" in directive
        or "No specialized critical fields matched" in directive,
    }


def _finding_summary(payload) -> list[dict]:
    out = []
    for f in getattr(payload, "real_data_findings", []) or []:
        out.append(
            {
                "finding_id": f.finding_id,
                "severity": f.severity,
                "metric": str(f.metric_value)[:400],
            }
        )
    return out


def _sc_findings_detail(payload, ids: list[str]) -> dict:
    detail = {}
    fmap = {f.finding_id: f for f in getattr(payload, "real_data_findings", []) or []}
    for fid in ids:
        f = fmap.get(fid)
        if f is None:
            detail[fid] = None
        else:
            detail[fid] = {
                "severity": f.severity,
                "metric_value": f.metric_value,
                "affected_columns": list(f.affected_columns),
            }
    return detail


def _orchestrate_full(dataset_name: str, rows: list[dict]) -> dict:
    from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest

    t0 = time.perf_counter()
    orch = HarnessOrchestrator()
    resp = orch.orchestrate(OrchestrationRequest(dataset_name=dataset_name, rows=rows))
    elapsed = round(time.perf_counter() - t0, 3)
    rd = resp.routing_decision
    payload = resp.primary_harness

    result = {
        "seconds": elapsed,
        "routed_industry": getattr(payload.industry, "value", str(payload.industry)),
        "routing_decision_industry": getattr(rd.primary_industry, "value", str(rd.primary_industry)),
        "scores": {k: round(v, 4) for k, v in (rd.scores or {}).items()},
        "matched_signals": {k: v for k, v in (rd.matched_signals or {}).items() if v},
        "secondary_industries": [getattr(i, "value", str(i)) for i in rd.secondary_industries],
        "sub_domain": payload.sub_domain,
        "confidence": round(float(payload.dataset_profile.confidence), 3),
        "gate_failures": [
            {"gate_id": g.gate_id, "severity": g.severity, "details": (g.details or "")[:200]}
            for g in payload.gate_results
            if not g.passed
        ],
        "finding_ids": [f.finding_id for f in payload.real_data_findings],
        "findings": _finding_summary(payload),
        "what_is_critical_matched": [
            {"pattern": fg.field_pattern, "matched": list(fg.matched_columns)} for fg in payload.what_is_critical
        ],
        "what_to_ignore_matched": [
            {"pattern": fg.field_pattern, "matched": list(fg.matched_columns)} for fg in payload.what_to_ignore
        ],
        "fabrication_check": _fabrication_check(payload, dataset_name),
    }

    # Supply-chain secondary/direct capability: if the SC harness ran as a
    # secondary perspective (dual-nature datasets), capture its findings too.
    sc_secondary = next(
        (p for p in resp.secondary_harnesses if getattr(p.industry, "value", "") == "supply_chain"),
        None,
    )
    if sc_secondary is not None:
        result["supply_chain_secondary_findings"] = _finding_summary(sc_secondary)
        result["supply_chain_secondary_fabrication_check"] = _fabrication_check(
            sc_secondary, dataset_name + " (sc-secondary)"
        )
    return result


def _direct_sc_run(dataset_name: str, rows: list[dict]) -> dict:
    """Run the SupplyChainHarness DIRECTLY (bypassing routing) to measure what
    the SC harness itself fires on this dataset - the dual-nature capability
    check for DataCo/Olist."""
    from libs.harness_core.profiler import profile_tabular_data
    from services.supply_chain_harness.harness import SupplyChainHarness

    profile = profile_tabular_data(dataset_name + "_sc_direct", rows)
    harness = SupplyChainHarness()
    affinity = harness.detect_affinity(profile)
    payload = harness.build_harness_payload(profile, sample_rows=rows[:10000] if len(rows) > 10000 else rows)
    return {
        "sc_affinity": round(affinity, 4),
        "sub_domain": payload.sub_domain,
        "finding_ids": [f.finding_id for f in payload.real_data_findings],
        "otif_late_delivery": _sc_findings_detail(
            payload,
            [
                "SC_FINDING_15_OTIF_LATE_DELIVERY_AND_PROMISE_MISS",
                "SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK",
                "SC_FINDING_16_AMOUNT_INTEGRITY_AND_DUPLICATES",
                "SC_FINDING_17_BENFORD_FIRST_DIGIT_AUDIT",
            ],
        ),
        "fabrication_check": _fabrication_check(payload, dataset_name + " (sc-direct)"),
    }


def _gt_dataco_otif(rows: list[dict]) -> dict:
    """Ground truth for the DataCo OTIF storyline on the rows actually used."""
    import statistics

    n = 0
    late = 0
    flagged = 0
    flagged_not_late = 0
    unflagged_late = 0
    neg_benefit = 0
    real_days: list[float] = []
    sched_days: list[float] = []
    for r in rows:
        try:
            real = float(r.get("Days for shipping (real)"))
            sched = float(r.get("Days for shipment (scheduled)"))
        except (TypeError, ValueError):
            continue
        n += 1
        is_late = real > sched
        late += 1 if is_late else 0
        real_days.append(real)
        sched_days.append(sched)
        flag_raw = (r.get("Late_delivery_risk") or "0").strip()
        is_flagged = flag_raw == "1"
        flagged += 1 if is_flagged else 0
        if is_flagged and not is_late:
            flagged_not_late += 1
        elif not is_flagged and is_late:
            unflagged_late += 1
        try:
            if float(r.get("Benefit per order") or 0) < 0:
                neg_benefit += 1
        except (TypeError, ValueError):
            pass
    return {
        "rows_compared": n,
        "late_vs_scheduled_pct": round(100.0 * late / n, 2) if n else None,
        "avg_days_shipping_real": round(statistics.mean(real_days), 3) if real_days else None,
        "avg_days_shipment_scheduled": round(statistics.mean(sched_days), 3) if sched_days else None,
        "late_delivery_risk_flag_pct": round(100.0 * flagged / n, 2) if n else None,
        "flagged_but_on_time": flagged_not_late,
        "unflagged_but_late": unflagged_late,
        "negative_benefit_rows": neg_benefit,
        "negative_benefit_pct": round(100.0 * neg_benefit / n, 2) if n else None,
    }


def _gt_scms_delivery(rows: list[dict]) -> dict:
    import datetime as _dt

    def parse(v):
        if not v:
            return None
        v = v.strip()
        for fmt in ("%d-%b-%y", "%Y-%m-%d", "%m/%d/%Y"):
            try:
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
    return {
        "rows": n,
        "late_vs_scheduled_pct": round(100.0 * late / n, 2),
        "early_vs_scheduled_pct": round(100.0 * early / n, 2),
        "undeliverable_dates_pct": round(100.0 * undated / n, 2),
        "freight_cost_non_numeric_rows": freight_non_numeric,
    }


def run_cmapss(out: dict) -> None:
    path = _cached("cmapss_train_FD001.txt", CMAPSS_URL)
    rows_raw, total, _ = load_rows(path, has_header=False)
    m = _orchestrate_full("nasa_cmapss_fd001_train_raw", rows_raw)
    m.update({"variant": "raw (col_1..col_26)", "rows_seen": total, "rows_used": len(rows_raw),
              "source_url": CMAPSS_URL, "member_file": "cmapss_train_FD001.txt"})
    m["ground_truth"] = {
        "n_units": len({(r.get("unit") or r.get("col_1")) for r in rows_raw}),
        "constant_columns": sorted(
            k for k in rows_raw[0]
            if k not in ("col_1", "col_2") and len({str(r.get(k)) for r in rows_raw}) == 1
        ),
    }
    out["nasa_cmapss_fd001_train_raw"] = m
    print("cmapss raw:", m["routed_industry"], m["seconds"], "s | fabrication_eliminated:",
          m["fabrication_check"]["fabrication_eliminated"], flush=True)

    rows_named, _, _ = load_rows(path, has_header=False, synthetic_header=CMAPSS_HEADER)
    m2 = _orchestrate_full("nasa_cmapss_fd001_train_named", rows_named)
    m2.update({"variant": "named (unit,cycle,op_setting_*,sensor_*)", "rows_seen": total,
               "rows_used": len(rows_named), "source_url": CMAPSS_URL,
               "member_file": "cmapss_train_FD001.txt"})
    out["nasa_cmapss_fd001_train_named"] = m2
    print("cmapss named:", m2["routed_industry"], m2["seconds"], "s", flush=True)


def run_scms(out: dict) -> None:
    path = _cached("SCMS_Delivery_History_Dataset.csv", SCMS_URL)
    rows, total, _ = load_rows(path)
    m = _orchestrate_full("scms_delivery_history", rows)
    m.update({"source_url": SCMS_URL, "rows_seen": total, "rows_used": len(rows),
              "member_file": "SCMS_Delivery_History_Dataset.csv"})
    m["ground_truth"] = _gt_scms_delivery(rows)
    m["direct_sc_run"] = _direct_sc_run("scms_delivery_history", rows)
    out["scms_delivery_history"] = m
    print("scms:", m["routed_industry"], m["scores"].get("supply_chain"), "vs accounting",
          m["scores"].get("accounting"), "|", m["seconds"], "s", flush=True)


def run_dataco(out: dict) -> None:
    path = _cached("DataCoSupplyChainDataset.csv", DATACO_URL)
    t0 = time.perf_counter()
    rows, total, _ = load_rows(path)
    load_s = round(time.perf_counter() - t0, 1)
    m = _orchestrate_full("dataco_smart_supply_chain", rows)
    m.update({"source_url": DATACO_URL, "rows_seen": total, "rows_used": len(rows),
              "load_seconds": load_s, "member_file": "DataCoSupplyChainDataset.csv"})
    m["ground_truth"] = _gt_dataco_otif(rows)
    m["direct_sc_run"] = _direct_sc_run("dataco_smart_supply_chain", rows)
    out["dataco_smart_supply_chain"] = m
    print("dataco:", m["routed_industry"], "conf", m["confidence"], "| secondary:", m["secondary_industries"],
          "|", m["seconds"], "s", flush=True)


def run_olist(out: dict) -> None:
    orders_p = _cached("olist_orders_dataset.csv", OLIST_ORDERS_URL)
    items_p = _cached("olist_order_items_dataset.csv", OLIST_ITEMS_URL)
    orders, _, _ = load_rows(orders_p)
    items, _, _ = load_rows(items_p)
    omap = {r["order_id"]: r for r in orders}
    merged = []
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
    m = _orchestrate_full("olist_orders_items_merged", merged)
    m.update({"source_url": OLIST_ORDERS_URL, "items_url": OLIST_ITEMS_URL,
              "rows_seen": len(merged), "rows_used": len(merged),
              "member_file": "olist_orders_dataset.csv + olist_order_items_dataset.csv (inner join on order_id)"})
    out["olist_orders_items_merged"] = m
    print("olist:", m["routed_industry"], "conf", m["confidence"], "| secondary:", m["secondary_industries"],
          "|", m["seconds"], "s", flush=True)


def main() -> None:
    with open(VALIDATION_JSON, encoding="utf-8") as f:
        validation = json.load(f)
    # Merge with any earlier round5_revalidation entries so step-wise reruns
    # keep results from the other datasets.
    results: dict = dict(validation.get("round5_revalidation") or {})
    steps = sys.argv[1:] or ["cmapss", "scms", "dataco", "olist"]
    runners = {"cmapss": run_cmapss, "scms": run_scms, "dataco": run_dataco, "olist": run_olist}
    for step in steps:
        runners[step](results)

    validation["round5_revalidation"] = results
    save_json(VALIDATION_JSON, validation)
    print("WROTE round5_revalidation block ->", VALIDATION_JSON)


if __name__ == "__main__":
    main()
