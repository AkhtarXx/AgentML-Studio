"""Wave 1, Item 3 — ML Test Score (auto-computed, honestly labeled).

FROZEN mapping pinned against the LIVE harness catalogs (any new gate id
breaks the test until it is mapped — that is the freeze); the docstring
publishes the mapping verbatim. The score is deterministic from stored runs
(proven across processes), drops and NAMES the failing gates on planted gate
failures, and a fully-passing mature dataset with verified replay + stored
monitor results reaches the top band. The label is honest everywhere:
"ML-readiness score (Breck-aligned, covering X of 28 tests)" — never a claim
of full Breck coverage. No CLI subcommand exists (cli.py is untouched).
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

from studio.datalake import DataLake
from studio.ml_test_score import (
    BRECK_TEST_SLOTS,
    BRECK_TESTS,
    GATE_BRECK_CATEGORIES,
    SCORE_LABEL_MAX_COVERAGE,
    compute_ml_test_score,
    score_label,
)
from studio.mcp_server import StudioMCP, StudioTools, _tool_specs

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# the frozen mapping is pinned against the live catalogs + published verbatim
# ---------------------------------------------------------------------------


def _all_live_gate_ids() -> set[str]:
    """Every gate id every harness can declare, plus the general fallback's."""
    from services.accounting_harness.harness import AccountingHarness
    from services.accounting_harness.playbooks import ACCOUNTING_SUB_DOMAINS
    from services.banking_harness.harness import BankingHarness
    from services.banking_harness.playbooks import SUB_DOMAINS as BANKING_SUB_DOMAINS
    from services.ecommerce_harness.harness import EcommerceHarness
    from services.ecommerce_harness.playbooks import SUB_DOMAINS as ECOMMERCE_SUB_DOMAINS
    from services.healthcare_harness.harness import HealthcareHarness
    from services.healthcare_harness.playbooks import HEALTHCARE_SUB_DOMAINS
    from services.hr_harness.harness import HRHarness
    from services.hr_harness.playbooks import SUB_DOMAINS as HR_SUB_DOMAINS
    from services.orchestrator_service.orchestrator import GeneralFallbackHarness
    from services.supply_chain_harness.harness import SupplyChainHarness
    from services.supply_chain_harness.playbooks import SUB_DOMAINS as SC_SUB_DOMAINS
    from services.timeseries_harness.harness import TimeSeriesHarness
    from services.timeseries_harness.playbooks import SUB_DOMAINS as TS_SUB_DOMAINS

    ids: set[str] = set()
    for harness, sub_domains in (
        (AccountingHarness(), ACCOUNTING_SUB_DOMAINS),
        (BankingHarness(), BANKING_SUB_DOMAINS),
        (EcommerceHarness(), ECOMMERCE_SUB_DOMAINS),
        (HealthcareHarness(), HEALTHCARE_SUB_DOMAINS),
        (HRHarness(), HR_SUB_DOMAINS),
        (SupplyChainHarness(), SC_SUB_DOMAINS),
        (TimeSeriesHarness(), TS_SUB_DOMAINS),
    ):
        for sub_domain in sub_domains:
            ids.update(gate.gate_id for gate in harness.get_quality_gates(sub_domain))
    ids.update(gate.gate_id for gate in GeneralFallbackHarness().get_quality_gates("general"))
    return ids


def test_frozen_mapping_pins_every_live_gate_id() -> None:
    live = _all_live_gate_ids()
    assert live, "the harness catalogs expose no gates?!"
    assert set(GATE_BRECK_CATEGORIES) == live, (
        "the frozen gate->Breck mapping is out of sync with the live catalogs: "
        f"unmapped={sorted(live - set(GATE_BRECK_CATEGORIES))}, "
        f"gone={sorted(set(GATE_BRECK_CATEGORIES) - live)}"
    )
    assert set(GATE_BRECK_CATEGORIES.values()) <= {"data", "model"}
    # no gate maps to infrastructure/monitoring: those Breck categories are
    # evidenced by the verify_training_run / monitor_model joins instead
    assert len(GATE_BRECK_CATEGORIES) == 58


def test_mapping_is_published_verbatim_in_the_docstring() -> None:
    from studio.ml_test_score import __doc__ as module_doc

    assert module_doc is not None
    flat = " ".join(module_doc.split())  # wrap-insensitive comparison
    assert "GATE_BRECK_CATEGORIES = {" in flat
    for gate, category in GATE_BRECK_CATEGORIES.items():
        assert f'"{gate}": "{category}",' in flat, f"{gate} missing from the published mapping"
    # the honest-labeling contract is stated in the docstring
    assert "NEVER claims full Breck coverage" in flat
    assert "covering X of 28 tests" in flat


def test_breck_slots_are_seven_and_honestly_labeled() -> None:
    assert len(BRECK_TEST_SLOTS) == SCORE_LABEL_MAX_COVERAGE == 7
    assert sum(len(tests) for tests in BRECK_TESTS.values()) == 28
    assert all(len(tests) == 7 for tests in BRECK_TESTS.values())
    # the approximate Model mapping is flagged as approximate, never silent
    assert BRECK_TEST_SLOTS["model_slice_quality"]["alignment"].startswith("approximate")
    # the label never claims full coverage
    for covered in range(0, SCORE_LABEL_MAX_COVERAGE + 1):
        label = score_label(covered)
        assert label.startswith("ML-readiness score (Breck-aligned, covering ")
        assert f"of 28 tests)" in label
        assert label != "ML Test Score"


# ---------------------------------------------------------------------------
# planted gate failures -> the score drops, naming the failing gates
# ---------------------------------------------------------------------------


def _flawed_rows() -> list[dict]:
    rows: list[dict] = []
    for i in range(40):
        rows.append({
            "group_id": f"G{i % 5 + 1}",
            "loan_amnt": 5000 + 250 * i,
            "int_rate": 5.1 + 0.7 * i,
            "credit_score": "?" if i % 5 in (2, 3) else 600 + 12 * i,
            "recoveries": (900 + 40 * i) if i % 4 == 0 else 0.0,
            "default": 1 if i % 4 == 0 else 0,
        })
    rows.append(dict(rows[2]))
    rows.append(dict(rows[3]))
    return rows


def _clean_credit_rows(seed: str = "bank_1", n: int = 60) -> list[dict]:
    """The ablation suite's clean credit base (clean controls pass all gates)."""
    def logistic(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    rng = random.Random(seed)
    rows = []
    for i in range(n):
        fico = rng.randint(560, 820)
        dti = round(rng.uniform(4, 42), 1)
        p = logistic(0.006 * (650 - fico) + 0.03 * dti - 2.2)
        rows.append({
            "loan_id": 1000 + i,
            "loan_amnt": rng.randint(3000, 35000),
            "int_rate": round(rng.uniform(5, 22), 2),
            "fico_score": fico,
            "dti_ratio": dti,
            "employment_years": round(rng.uniform(0, 18), 1),
            "is_default": 1 if rng.random() < p else 0,
        })
    return rows


def test_planted_gate_failures_drop_the_score_and_name_the_gates(tmp_path: Path) -> None:
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("clean", _clean_credit_rows(), target="is_default")
    lake.register_rows("flawed", _flawed_rows(), target="default")

    clean = compute_ml_test_score(lake, "clean")
    flawed = compute_ml_test_score(lake, "flawed")

    assert clean["failing_gates"] == []
    assert flawed["score"] < clean["score"], (
        f"planted failures must drop the score: clean={clean['score']}, flawed={flawed['score']}"
    )
    failing = [gate["gate_id"] for gate in flawed["failing_gates"]]
    assert "BNK-GATE-01" in failing  # the planted leakage gate, named
    assert flawed["band"] != "top"
    # the failing gates are named per slot too
    assert "BNK-GATE-01" in flawed["slots"]["data_meta_level_requirements"]["gates_failing"]
    # honest partial coverage for a bank dataset (no privacy gate routes here)
    assert clean["covered"] < SCORE_LABEL_MAX_COVERAGE
    assert clean["band"] == "partial"
    assert any("no platform evidence surface" in note for note in clean["notes"])


# ---------------------------------------------------------------------------
# determinism: same stored run -> identical score across processes
# ---------------------------------------------------------------------------

_SUBPROCESS_SCORE = (
    "import json, sys\n"
    "from studio.datalake import DataLake\n"
    "from studio.ml_test_score import compute_ml_test_score\n"
    "lake = DataLake(root=sys.argv[1])\n"
    "print(json.dumps(compute_ml_test_score(lake, sys.argv[2]), sort_keys=True))\n"
)


def test_score_is_identical_across_processes(tmp_path: Path) -> None:
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("flawed", _flawed_rows(), target="default")

    outputs = [
        subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_SCORE, str(tmp_path / "lake"), "flawed"],
            capture_output=True, text=True, cwd=str(REPO_ROOT), check=True,
        ).stdout
        for _ in range(2)
    ]
    assert outputs[0] == outputs[1]
    in_process = json.dumps(compute_ml_test_score(DataLake(root=tmp_path / "lake"), "flawed"),
                            sort_keys=True)
    assert json.loads(in_process) == json.loads(outputs[0])


# ---------------------------------------------------------------------------
# fully-passing mature dataset + verified replay + monitor results -> top band
# ---------------------------------------------------------------------------


def _clinical_rows(seed: str = "clin_mature", n: int = 120) -> list[dict]:
    """The ablation suite's clean clinical base (no timestamps: the temporal
    mandate would fire on any date column — see the module docstring)."""
    def logistic(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    rng = random.Random(seed)
    rows = []
    for i in range(n):
        age = rng.randint(35, 85)
        heart_rate = max(50, int(rng.gauss(82, 12)))
        spo2 = round(min(100.0, rng.uniform(92, 100)), 1)
        systolic = int(rng.gauss(128, 18))
        diastolic = int(systolic - rng.randint(35, 55))
        p = logistic(0.05 * (age - 65) + 0.015 * (heart_rate - 80) - 1.0)
        rows.append({
            "encounter_id": 5000 + i,
            "patient_id": 9000 + i,
            "age": age,
            "heart_rate": heart_rate,
            "spo2": spo2,
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "in_hospital_mortality": 1 if rng.random() < p else 0,
        })
    return rows


def test_mature_dataset_with_replay_and_monitor_scores_top(tmp_path: Path) -> None:
    lake = DataLake(root=tmp_path / "lake")
    rows = _clinical_rows()
    lake.register_rows("mature", rows, target="in_hospital_mortality")
    tools = StudioTools(lake)

    # before any modelling: clean ingest, but infra/monitor evidence is missing
    early = compute_ml_test_score(lake, "mature")
    assert early["failing_gates"] == []
    assert early["covered"] == 4 and early["band"] == "partial"

    # train through the guarded tool path (saves manifest + report), then
    # store a monitor result the documented way (models/monitor*.json)
    split = tools.split_dataset("mature", target="in_hospital_mortality")
    trained = tools.train_model("mature", split["manifest_id"], {
        "task": "classification",
        "features": ["age", "heart_rate", "spo2", "systolic_bp", "diastolic_bp"],
    })
    assert trained["version"] == 1  # the receipt pins the trained version
    lake.save_version("mature", rows)  # candidate version for monitoring

    from libs.harness_core.training_split import SplitManifest
    from studio.monitor import monitor_model

    models_dir = Path(lake._dataset_dir("mature")) / "models"
    manifest = SplitManifest.model_validate_json(
        (Path(lake._dataset_dir("mature")) / "manifests" / f"{split['manifest_id']}.json"
         ).read_text(encoding="utf-8")
    )
    report = json.loads((models_dir / trained["report"]).read_text(encoding="utf-8"))
    ledger = tmp_path / "ledger.sqlite"
    monitored = monitor_model(lake, manifest, report, candidate_version=2,
                              holdout_ledger=ledger)
    assert monitored["alerts"] == [] and monitored["outcomes"]["status"] == "observed"
    (models_dir / "monitor_v2.json").write_text(
        json.dumps(monitored, default=str), encoding="utf-8")

    score = compute_ml_test_score(lake, "mature")
    assert score["score"] == score["covered"] == SCORE_LABEL_MAX_COVERAGE
    assert score["band"] == "top"
    assert score["label"] == "ML-readiness score (Breck-aligned, covering 7 of 28 tests)"
    # every category has passing evidence
    assert score["categories"] == {
        category: {"covered": expect, "passing": expect}
        for category, expect in (("data", 3), ("model", 1), ("infrastructure", 1), ("monitoring", 2))
    }
    # the infra slot passed via the deterministic replay of the stored report
    assert score["slots"]["infra_training_reproducible"]["reports_stored"] == 1
    assert score["slots"]["infra_training_reproducible"]["replay_failures"] == []
    # scoring is read-only: no new holdout consults were recorded by the score
    from studio.holdout_ledger import consultation_count
    assert consultation_count(manifest.manifest_hash, path=ledger) == 1  # monitor's own consult


def test_tampered_report_fails_the_infra_slot(tmp_path: Path) -> None:
    """A stored report that no longer replays fails 'training is reproducible'."""
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("mature", _clinical_rows(n=60), target="in_hospital_mortality")
    tools = StudioTools(lake)
    split = tools.split_dataset("mature", target="in_hospital_mortality")
    trained = tools.train_model("mature", split["manifest_id"], {
        "task": "classification", "features": ["age", "heart_rate"]})

    models_dir = Path(lake._dataset_dir("mature")) / "models"
    report_path = models_dir / trained["report"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["test"]["scores"]["auc"] = 0.99  # tampered score
    report_path.write_text(json.dumps(report), encoding="utf-8")

    score = compute_ml_test_score(lake, "mature")
    slot = score["slots"]["infra_training_reproducible"]
    assert slot["covered"] is True and slot["passing"] is False
    assert slot["replay_failures"] and "ValueError" in slot["replay_failures"][0]["error"]
    assert score["band"] != "top"


# ---------------------------------------------------------------------------
# MCP exposure (and NO CLI subcommand)
# ---------------------------------------------------------------------------


def test_ml_test_score_is_an_mcp_tool(tmp_path: Path) -> None:
    mcp = StudioMCP(root=tmp_path / "lake", ingest_root=tmp_path)
    mcp.tools.lake.register_rows("flawed", _flawed_rows(), target="default")

    spec = next(item for item in _tool_specs() if item["name"] == "ml_test_score")
    assert spec["annotations"] == {"readOnlyHint": True}
    assert spec["inputSchema"]["required"] == ["name"]

    result = json.loads(mcp._tools_call({"name": "ml_test_score", "arguments": {"name": "flawed"}})
                         ["content"][0]["text"])
    assert result["label"] == score_label(result["covered"])
    assert result["receipt"]["tool"] == "ml_test_score"  # envelope rides along
    with pytest.raises(Exception, match="no version 9"):
        mcp._tool_ml_test_score({"name": "flawed", "version": 9})

    # honest labeling on the tool description too
    assert "covering up to 7 of 28 tests" in spec["description"]
    assert "Breck" in spec["description"]


def test_no_cli_subcommand_was_added() -> None:
    """cli.py is not ours: the score ships as an MCP tool only."""
    cli_source = (REPO_ROOT / "studio" / "cli.py").read_text(encoding="utf-8")
    assert "ml_test_score" not in cli_source
    assert "ml-test-score" not in cli_source
