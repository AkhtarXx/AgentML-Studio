"""Supplementary read-only probe: dump the full directive payload text for two
datasets so protected-attribute ('sex', 'race') mentions can be verified beyond
the runner's summary dict (runner only exposes checklist counts).

Measurement only; no harness state is mutated.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmark.real_data.runner import load_rows  # noqa: E402
from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest  # noqa: E402


def dump(dataset_name, rows, needles):
    orch = HarnessOrchestrator()
    resp = orch.orchestrate(OrchestrationRequest(dataset_name=dataset_name, rows=rows))
    payload = resp.primary_harness
    blobs = {}
    blobs["agent_checklist"] = "\n".join(str(i) for i in (getattr(payload, "agent_checklist", []) or []))
    blobs["what_is_critical"] = "\n".join(str(f.__dict__) for f in payload.what_is_critical)
    blobs["what_to_ignore"] = "\n".join(str(f.__dict__) for f in payload.what_to_ignore)
    for attr in ("directive", "directive_text", "output_directive", "next_step_directive", "guidance"):
        v = getattr(payload, attr, None)
        if v:
            blobs[attr] = str(v)
    print("=" * 30, dataset_name, "=" * 30)
    for name, blob in blobs.items():
        if not blob:
            continue
        low = blob.lower()
        hits = [n for n in needles if n in low]
        print(f"-- {name}: protected-mention hits={hits}")
        if hits:
            for line in blob.splitlines():
                if any(n in line.lower() for n in needles):
                    print("   >", line.strip()[:300])


def main():
    hf_rows, _, _ = load_rows(os.path.join(_HERE, "data", "heart_failure.zip"))
    dump("heart_failure_clinical_records", hf_rows, ["sex", "gender", "protected", "fairness", "demographic"])
    db_rows, _, _ = load_rows(os.path.join(_HERE, "data", "diabetes_130.zip"), max_rows=3000)
    dump("diabetes_130_us_hospitals", db_rows, ["race", "gender", "protected", "fairness", "demographic", "age"])


if __name__ == "__main__":
    main()
