"""Regression tests for the end-to-end review's must-fix items (PHI, guardrails, ingest, IV)."""

from __future__ import annotations

from pathlib import Path

import pytest

from libs.harness_core.gate_spec import AGE_90_PLUS, REDACTED, redact_value
from libs.harness_core.profiler import profile_tabular_data
from services.banking_harness.harness import _woe_iv_from_counts
from services.healthcare_harness.harness import HealthcareHarness
from studio.actions._util import code_lines
from studio.datalake import DataLake
from studio.mcp_server import StudioMCP, ToolArgumentError
from studio.prep_session import PrepSession


def _hipaa_gate(profile, rows):
    gates = HealthcareHarness().evaluate_quality_gates(profile, sample_rows=rows)
    return next(g for g in gates if g.gate_id == "hipaa_phi_unmasked_identifier")


# 1 — raw PHI never leaves in a serialized payload
def test_payload_json_has_no_raw_phi() -> None:
    rows = [
        {
            "patient_name": f"Jane Doe{i}",
            "ssn": f"123-45-67{i:02d}",
            "contact": "5551234567",
            "notes": "call john@x.com",
            "readmitted": i % 2,
        }
        for i in range(20)
    ]
    profile = profile_tabular_data("phi", rows)
    payload_json = HealthcareHarness().build_harness_payload(profile, sample_rows=rows).model_dump_json()
    for raw in ("Jane Doe", "123-45-6700", "5551234567", "john@x.com"):
        assert raw not in payload_json


def test_redact_value_ages_and_embedded_identifiers() -> None:
    assert redact_value("95", "age") == AGE_90_PLUS
    assert redact_value(95, "PatientAge") == AGE_90_PLUS
    assert redact_value(95, "average") == 95  # not an age column
    assert redact_value("call john@x.com", "notes") == REDACTED


# 2 — HIPAA gate: regex age columns, no-rows fallback, bare-digit identifiers
def test_hipaa_gate_catches_renamed_age_and_bare_digit_ids() -> None:
    rows = [{"patient_age_years": 97, "ref": "123456789", "readmitted": 1}] * 5
    profile = profile_tabular_data("hipaa", rows)
    gate = _hipaa_gate(profile, None)  # no rows: must still scan sample values
    assert gate.passed is False
    assert {"patient_age_years", "ref"} <= set(gate.affected_columns)


def test_hipaa_gate_does_not_certify_without_values() -> None:
    profile = profile_tabular_data("schema_only", [{"heart_rate": 70, "readmitted": 0}])
    for col in profile.columns:
        col.sample_values = []
    gate = _hipaa_gate(profile, None)
    assert "NOT certified" in gate.details


# 4 — B2 cannot be bypassed by promoting a decoy target
def test_rename_decoy_then_drop_real_target_is_blocked(tmp_path: Path) -> None:
    lake = DataLake(root=tmp_path / "lake")
    rows = [
        {"flag": i % 2, "loan_amnt": 1000 + 37 * i, "default": 1 if i % 4 == 0 else 0}
        for i in range(40)
    ]
    lake.register_rows("loans", rows)
    session = PrepSession(lake)
    assert lake.get_profile("loans").metadata.get("resolved_target") == "default"

    renamed = session.apply("loans", "rename_column", {"old_name": "flag", "new_name": "is_fraud"})
    assert renamed.blocked is False
    dropped = session.apply("loans", "drop_columns", {"columns": ["default"]})
    assert dropped.blocked is True and "B2" in (dropped.blocked_reason or "")


# 5 — a column name cannot break out of the generated code comment
def test_code_header_escapes_column_names() -> None:
    evil = "amt\nimport os; os.system('calc')  #"
    lines = "\n".join(code_lines("drop_columns", {"dataset": "d", "columns": [evil]})).splitlines()
    assert not any(line.startswith("import os") for line in lines)


# 6 — MCP ingest_file is confined to the ingest root
def test_mcp_ingest_file_outside_root_is_refused(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "secret.csv"
    outside.write_text("a,b\n1,2\n", encoding="utf-8")
    mcp = StudioMCP(lake=DataLake(root=tmp_path / "lake"), ingest_root=allowed)
    with pytest.raises(ToolArgumentError):
        mcp._tool_ingest_file({"name": "leak", "path": str(outside)})


# 7 — a failed save/replace keeps the previous data intact
def test_failed_replace_keeps_old_dataset(tmp_path: Path, monkeypatch) -> None:
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("d", [{"x": i, "y": i % 2} for i in range(10)])

    def boom(*_args, **_kwargs):
        raise RuntimeError("harness crashed")

    monkeypatch.setattr(lake, "_orchestrate", boom)
    with pytest.raises(RuntimeError):
        lake.register_rows("d", [{"x": 99, "y": 1}] * 3, replace=True)
    with pytest.raises(RuntimeError):
        lake.save_version("d", [{"x": 5, "y": 0}] * 4)

    assert [h.name for h in lake.list_datasets()] == ["d"]
    assert lake.latest_version("d") == 1
    assert lake.get_rows("d")[1]["x"] == 1  # still typed by v1's profile
    assert not list((tmp_path / "lake").glob("*.csv"))  # no temp files left behind


# 8 — Laplace-smoothed IV is 0 when goods and bads are distributed identically
def test_iv_is_zero_for_identical_distributions() -> None:
    _, iv = _woe_iv_from_counts([[10, 1]] * 10, total_goods=100, total_bads=10)
    assert iv == pytest.approx(0.0, abs=1e-12)
