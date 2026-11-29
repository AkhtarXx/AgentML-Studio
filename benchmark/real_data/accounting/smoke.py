"""Quick smoke: verify run_harness import chain + output shape on 300 rows.

MEASUREMENT ONLY. Run from repo root:
    python -m benchmark.real_data.accounting.smoke
"""
from __future__ import annotations

from benchmark.real_data.runner import run_harness

rows = []
for i in range(300):
    rows.append(
        {
            "check_date": f"2024-{(i % 12) + 1:02d}-15",
            "voucher_number": f"V{i:06d}",
            "department_name": ["FINANCE", "POLICE", "WATER"][i % 3],
            "vendor_name": f"VENDOR {i % 40}",
            "amount": float((i % 900) + 1) * 12.34,
        }
    )

result = run_harness("smoke_payments", rows)
print("routed_industry:", result["routed_industry"])
print("routing_decision_industry:", result["routing_decision_industry"])
print("seconds:", result["seconds"])
print("findings:", [(f["finding_id"], f["severity"]) for f in result["findings"]])
print("gate_failures:", [(g["gate_id"], g["severity"]) for g in result["gate_failures"]])
print("smoke OK")
