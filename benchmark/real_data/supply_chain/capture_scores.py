"""One-off: capture full routing score dicts for SCMS + DataCo (grading evidence)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.real_data.runner import load_rows  # noqa: E402

from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

for name, path in [
    ("scms_delivery_history", os.path.join(HERE, "data", "SCMS_Delivery_History_Dataset.csv")),
    ("dataco_smart_supply_chain", os.path.join(HERE, "data", "DataCoSupplyChainDataset.csv")),
]:
    rows, total, _ = load_rows(path)
    orch = HarnessOrchestrator()
    resp = orch.orchestrate(OrchestrationRequest(dataset_name=name, rows=rows))
    rd = resp.routing_decision
    print(name, "scores:", json.dumps(rd.scores), "primary:", rd.primary_industry, flush=True)
    print(name, "rationale:", str(getattr(rd, "rationale", ""))[:400], flush=True)
