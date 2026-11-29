"""Reproduce the Chicago MemoryError in isolation, with a traceback.

MEASUREMENT ONLY. Run from repo root:
    python -m benchmark.real_data.accounting.repro_chicago
"""
from __future__ import annotations

import traceback

from benchmark.real_data.runner import load_rows, run_harness

PATH = r"benchmark/real_data/accounting/data/chicago_payments.csv"

for n in (50000, 100000):
    print(f"--- loading {n} rows ---", flush=True)
    rows, total, member = load_rows(PATH, max_rows=n)
    print(f"loaded rows={len(rows)} total_seen={total} member={member}", flush=True)
    vendors = {r.get("vendor_name") for r in rows}
    contracts = {r.get("contract_number") for r in rows}
    print(f"unique vendors={len(vendors)} unique contracts={len(contracts)}", flush=True)
    try:
        result = run_harness("chicago_payments", rows)
        print(
            f"OK @ {n}: routed={result['routed_industry']} seconds={result['seconds']} "
            f"findings={len(result['findings'])}",
            flush=True,
        )
        break
    except MemoryError:
        print(f"MemoryError @ {n} rows", flush=True)
        traceback.print_exc()
        break
    except Exception as exc:  # noqa: BLE001
        print(f"{type(exc).__name__} @ {n} rows: {exc}", flush=True)
        traceback.print_exc()
        break
