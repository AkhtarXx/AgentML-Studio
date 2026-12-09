"""Real-dataset validation runner for the Multi-Industry Harness.

Shared infrastructure for the REAL-DATA validation round: downloads real
public datasets (UCI / GitHub / data portals — no API keys), parses them
with the stdlib (NO pandas in this project), runs them through the full
harness pipeline (profile -> route -> gates -> findings -> directive),
and records timings + outcomes for honest capability measurement.

Run from the repo root so `services.*` / `libs.*` imports resolve.

MEASUREMENT ONLY: this runner must never be used to mutate harness state.
"""
from __future__ import annotations

if __name__ == "__main__":
    print("runner.py is a shared library — import its functions; see SWARM round 4 instructions.")
    raise SystemExit(0)

import json
import os
import time
from typing import Any

from libs.harness_core.tabular_io import (
    DEFAULT_MAX_ROWS as DEFAULT_MAX_ROWS,
    USER_AGENT as USER_AGENT,
    download as download,
    load_rows as load_rows,
)


def run_harness(dataset_name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run the full orchestrator pipeline on real rows. Returns a measurement dict.

    Passes ALL rows: profiling sees everything; the orchestrator's internal
    max_rows guard (10k) truncates findings input and records it in metadata.
    """
    from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest

    orch = HarnessOrchestrator()
    t0 = time.perf_counter()
    resp = orch.orchestrate(OrchestrationRequest(dataset_name=dataset_name, rows=rows))
    elapsed = time.perf_counter() - t0
    payload = resp.primary_harness
    profile = payload.dataset_profile
    meta = getattr(profile, "metadata", None) or {}
    return {
        "dataset_name": dataset_name,
        "rows_submitted": len(rows),
        "seconds": round(elapsed, 3),
        "routed_industry": getattr(payload.industry, "value", str(payload.industry)),
        "routing_decision_industry": getattr(
            resp.routing_decision.primary_industry, "value", str(resp.routing_decision.primary_industry)
        ),
        "sub_domain": payload.sub_domain,
        "confidence": round(float(profile.confidence), 3),
        "row_count_in_profile": profile.row_count,
        "column_count": profile.column_count,
        "findings_rows_used": meta.get("sample_rows_truncated_to"),
        "gate_results_total": len(payload.gate_results),
        "gate_failures": [
            {
                "gate_id": g.gate_id,
                "severity": g.severity,
                "details": (g.details or "")[:300],
                "columns": list(g.affected_columns)[:12],
            }
            for g in payload.gate_results
            if not g.passed
        ],
        "findings": [
            {
                "finding_id": f.finding_id,
                "severity": f.severity,
                "title": f.title,
                "metric": f.metric_name,
                "value": str(f.metric_value)[:160],
            }
            for f in payload.real_data_findings
        ],
        "what_to_ignore_matched": sorted(
            {c for fg in payload.what_to_ignore for c in fg.matched_columns}
        ),
        "agent_checklist_items": len(getattr(payload, "agent_checklist", []) or []),
    }


def run_full(
    dataset_name: str,
    url: str,
    local_path: str,
    expected_industry: str,
    expected_notes: list[str] | None = None,
    delimiter: str | None = None,
    has_header: bool | None = None,
    synthetic_header: str | None = None,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """Download -> load -> run harness in one call. Returns a combined measurement dict."""
    download(url, local_path)
    rows, total, member = load_rows(
        local_path,
        max_rows=max_rows,
        delimiter=delimiter,
        has_header=has_header,
        synthetic_header=synthetic_header,
    )
    result = run_harness(dataset_name, rows)
    result.update(
        {
            "source_url": url,
            "local_path": local_path,
            "member_file": member,
            "rows_seen": total,
            "rows_used": len(rows),
            "expected_industry": expected_industry,
            "expected_notes": expected_notes or [],
        }
    )
    return result


def save_json(path: str, obj: Any) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    return path
