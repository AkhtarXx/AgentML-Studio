"""Full-fidelity diagnostics: re-run the SAME orchestrator pipeline as
benchmark.real_data.runner.run_harness but dump the COMPLETE payloads
(untruncated gate details, finding metric values, routing signals).

Purpose: the shared runner truncates gate details to 300 chars and finding
values to 160 chars, which hides the evidence needed to adjudicate quirks
(AIR values, top-IV column names, full sentinel lists). Measurement only.
"""
import json
import os
import time

from common import DATA_DIR, GERMAN_SCHEMA, RESULTS_DIR, ensure_imports

runner = ensure_imports()

from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest


def deep_truncate(obj, max_len=4000):
    if isinstance(obj, str):
        return obj if len(obj) <= max_len else obj[:max_len] + f"...[truncated {len(obj)} chars]"
    if isinstance(obj, dict):
        return {k: deep_truncate(v, max_len) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [deep_truncate(v, max_len) for v in obj]
    return obj


def full_run(key, name, rows):
    print(f"=== {key} ===")
    orch = HarnessOrchestrator()
    t0 = time.perf_counter()
    resp = orch.orchestrate(OrchestrationRequest(dataset_name=name, rows=rows))
    elapsed = time.perf_counter() - t0
    dump = json.loads(resp.model_dump_json())
    dump = deep_truncate(dump)
    dump["_elapsed_seconds"] = round(elapsed, 3)
    dump["_rows_submitted"] = len(rows)
    dump["_dataset_name"] = name

    routing = dump.get("routing_decision", {})
    print(f"  routing: primary={routing.get('primary_industry')} conf={routing.get('confidence')}")
    print(f"  matched signals: {json.dumps(routing.get('matched_signals', {}))[:600]}")

    payload = dump.get("primary_harness", {})
    for g in payload.get("gate_results", []):
        print(f"  GATE {g['gate_id']} passed={g['passed']} sev={g['severity']}")
        print(f"    cols={g.get('affected_columns')}")
        print(f"    details={g.get('details', '')[:400]}")
        if g.get("evidence"):
            print(f"    evidence={json.dumps(g['evidence'])[:400]}")
    for f in payload.get("real_data_findings", []):
        print(f"  FINDING {f['finding_id']} [{f['severity']}] {f['title']}")
        print(f"    metric={f.get('metric_name')} value={json.dumps(f.get('metric_value'))[:500]}")
        print(f"    interp={f.get('interpretation', '')[:300]}")

    path = runner.save_json(f"{RESULTS_DIR}/fulldetails_{key}.json", dump)
    print(f"  saved -> {path} ({elapsed:.1f}s)")


def main():
    german_zip = f"{DATA_DIR}/german_credit.zip"

    rows_g_raw, _, _ = runner.load_rows(german_zip, has_header=False, synthetic_header="auto")
    full_run("german_raw", "German Credit Statlog UCI 144", rows_g_raw)

    rows_g_schema, _, _ = runner.load_rows(german_zip, has_header=False, synthetic_header=GERMAN_SCHEMA)
    full_run("german_schema", "German Credit Statlog UCI 144", rows_g_schema)

    rows_bank, _, _ = runner.load_rows(f"{DATA_DIR}/bank-additional-full.csv", delimiter=";", has_header=True)
    full_run("bank", "Bank Marketing UCI 222 bank-additional-full", rows_bank)

    rows_tw_native, _, _ = runner.load_rows(f"{DATA_DIR}/taiwan_default.csv", has_header=True)
    full_run("taiwan_native", "Taiwan Default of Credit Card Clients UCI 350", rows_tw_native)

    rows_tw_doc, _, _ = runner.load_rows(f"{DATA_DIR}/taiwan_default_documented.csv", has_header=True)
    full_run("taiwan_doc", "Taiwan Default of Credit Card Clients UCI 350", rows_tw_doc)

    rows_gmsc, _, _ = runner.load_rows(f"{DATA_DIR}/gmsc_cs_training.csv", has_header=True)
    full_run("gmsc", "Give Me Some Credit Kaggle 2011 cs-training", rows_gmsc)


if __name__ == "__main__":
    main()
