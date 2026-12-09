"""Swarm Core Benchmark: shared-foundation robustness & edge-case suite.

Domain: `core` (owned by core-agent).

Exercises `libs/harness_core` (profiler, sota_stats, base_harness, models), the
`services/router_service` classifier, and the `services/orchestrator_service`
orchestrator end-to-end on 27 deliberately hostile edge datasets plus a
2000-row performance sanity check. The invariant everywhere is:

  * no exceptions for any degenerate / adversarial input,
  * payload fields well-formed (dtypes, tags, ratios, findings, gates),
  * the router ALWAYS returns exactly ONE industry, deterministically,
  * affinity ties resolve by stable ordering instead of crashing.
"""

from __future__ import annotations

import json
import random
import re
import time
from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

from libs.harness_core.base_harness import BaseIndustryHarness
from libs.harness_core.gate_spec import (
    AGE_90_PLUS,
    REDACTED,
    GateSpec,
    build_gate_evidence,
    capture_evidence_rows,
    resolve_spec_columns,
)
from libs.harness_core.models import (
    AgentChecklistItem,
    AgentHarnessPayload,
    ColumnSchema,
    DatasetProfile,
    IndustryType,
)
from libs.harness_core.profiler import (
    _is_null,
    _tokenize_column_name,
    canonical_token,
    coerce_numeric_values,
    dotted_numeric_aliases,
    parse_dirty_numeric,
    profile_tabular_data,
)
from libs.harness_core.sota_stats import compute_sota_statistical_findings
from services.orchestrator_service.app import app as orchestrator_app
from services.orchestrator_service.orchestrator import (
    GeneralFallbackHarness,
    HarnessOrchestrator,
    OrchestrationRequest,
)
from services.orchestrator_service.verification import (
    AgentReport,
    ChecklistSatisfactionClaim,
    DeclaredMetric,
    SplitProcedureClaim,
    VerifyAgentReportRequest,
)
from services.router_service.app import app as router_app
from services.router_service.classifier import (
    ALL_SPECIALIZED_INDUSTRIES,
    DomainRouterClassifier,
    RoutingDecision,
    _normalize_tokens,
    score_all_industries,
)

router_client = TestClient(router_app)
orchestrator_client = TestClient(orchestrator_app)

KNOWN_DTYPES = {"numeric", "categorical", "boolean", "datetime", "identifier", "text"}
KNOWN_TAGS = {
    "temporal",
    "balance",
    "monetary",
    "rate_or_ratio",
    "identifier",
    "status",
    "target",
}
MIN_ROUTER_CONFIDENCE = 0.20


# --------------------------------------------------------------------------------------
# Well-formedness helpers (applied to every edge case)
# --------------------------------------------------------------------------------------


def assert_profile_sane(profile: DatasetProfile, expected_rows: int | None = None) -> None:
    assert isinstance(profile, DatasetProfile)
    assert profile.row_count >= 0
    assert profile.column_count == len(profile.columns)
    if expected_rows is not None:
        assert profile.row_count == expected_rows
    for col in profile.columns:
        assert isinstance(col.name, str)
        assert col.dtype in KNOWN_DTYPES, f"{col.name}: unexpected dtype {col.dtype}"
        assert 0.0 <= col.null_ratio <= 1.0
        assert 0 <= col.unique_count <= max(1, profile.row_count)
        assert set(col.semantic_tags) <= KNOWN_TAGS
        assert isinstance(col.sample_values, list) and len(col.sample_values) <= 5


def assert_decision_sane(decision: RoutingDecision, expected: Any = None) -> None:
    # The router must ALWAYS return exactly one industry.
    assert isinstance(decision.primary_industry, IndustryType)
    assert isinstance(decision, RoutingDecision)
    assert decision.dataset_name
    assert isinstance(decision.scores, dict) and decision.scores
    for value in decision.scores.values():
        assert isinstance(value, float) and 0.0 <= value <= 1.0
    assert isinstance(decision.rationale, str) and decision.rationale.strip()
    assert isinstance(decision.secondary_industries, list)
    assert isinstance(decision.matched_signals, dict)
    for signals in decision.matched_signals.values():
        assert isinstance(signals, list)
        assert all(isinstance(s, str) for s in signals)

    top_key = max(decision.scores, key=lambda k: decision.scores[k])
    top_score = decision.scores[top_key]
    # Confidence always equals the top score (rounded), whichever branch was taken.
    assert abs(decision.confidence - top_score) <= 1e-9
    if decision.primary_industry == IndustryType.GENERAL:
        # GENERAL is only chosen when no industry cleared the confidence threshold.
        assert top_score < MIN_ROUTER_CONFIDENCE
    else:
        assert decision.primary_industry.value == top_key
        assert top_score >= MIN_ROUTER_CONFIDENCE

    if expected is not None:
        if isinstance(expected, (set, frozenset, list, tuple)):
            expected_set = set(expected)
        else:
            expected_set = {expected}
        assert decision.primary_industry in expected_set, (
            f"{decision.dataset_name}: routed to {decision.primary_industry.value} "
            f"(expected {[e.value for e in expected_set]}) scores={decision.scores}"
        )


def assert_payload_sane(
    payload: AgentHarnessPayload,
    allowed_industries: set[IndustryType],
) -> None:
    assert isinstance(payload, AgentHarnessPayload)
    assert payload.industry in allowed_industries
    assert isinstance(payload.sub_domain, str) and payload.sub_domain.strip()
    directive = payload.system_prompt_directive
    assert isinstance(directive, str) and directive.strip()
    assert "AI Agent Data Analysis Harness Directive" in directive

    for fg in list(payload.what_is_critical) + list(payload.what_to_ignore):
        assert isinstance(fg.field_pattern, str) and fg.field_pattern
        assert isinstance(fg.matched_columns, list)
        assert all(isinstance(c, str) for c in fg.matched_columns)
    for angle in payload.analysis_angles:
        assert angle.angle_id and angle.title
        assert angle.priority >= 1
    for gate in payload.quality_gates:
        assert gate.gate_id and gate.name
        assert gate.severity in {"blocker", "warning", "info"}
    for res in payload.gate_results:
        assert isinstance(res.passed, bool)
        assert res.gate_id and res.severity
        assert isinstance(res.affected_columns, list)
    for finding in payload.real_data_findings:
        assert finding.finding_id and finding.title
        # Round 7: "info" is a legal DomainFinding severity (core_stat_missing_value_columns,
        # core_stat_target_leakage_auroc_review).
        assert finding.severity in {"critical", "warning", "insight", "info"}
        assert finding.metric_name
        assert isinstance(finding.affected_columns, list)
    assert payload.step_by_step_workflow
    assert all(isinstance(s, str) and s.strip() for s in payload.step_by_step_workflow)

    # Round 3 (A1): machine-verifiable checklist invariants on every payload.
    item_ids = [item.item_id for item in payload.agent_checklist]
    assert len(item_ids) == len(set(item_ids)), "checklist item_ids must be unique"
    failed_gate_ids = {res.gate_id for res in payload.gate_results if not res.passed}
    unsatisfied_gate_items = {
        item.gate_id
        for item in payload.agent_checklist
        if item.gate_id is not None and not item.satisfied
    }
    assert failed_gate_ids <= unsatisfied_gate_items, (
        "every failed gate must carry a satisfied=false checklist item"
    )
    for item in payload.agent_checklist:
        assert isinstance(item.satisfied, bool)
        assert item.directive.strip()
        assert item.severity.strip()
    assert "## Agent Compliance Checklist" in directive

    profile = payload.dataset_profile
    assert profile.detected_industry == payload.industry
    assert 0.0 <= profile.confidence <= 1.0
    assert_profile_sane(profile)


def assert_response_sane(response: Any, decision: RoutingDecision) -> None:
    assert response.dataset_name == decision.dataset_name
    assert response.routing_decision.primary_industry == decision.primary_industry
    allowed = {decision.primary_industry, IndustryType.GENERAL}
    assert_payload_sane(response.primary_harness, allowed)
    assert isinstance(response.secondary_harnesses, list)
    for sec in response.secondary_harnesses:
        # Secondary perspectives come from their own industries by design.
        assert_payload_sane(sec, allowed | {sec.industry})
    combined = response.combined_system_prompt
    assert isinstance(combined, str) and combined.strip()
    assert "AI Agent Data Analysis Harness Directive" in combined


def _finding_has(
    payload: AgentHarnessPayload,
    finding_id: str,
    metric_key: str,
    member: str,
) -> None:
    """Assert a SOTA finding lists `member` under metric_value[metric_key]."""
    matches = [f for f in payload.real_data_findings if f.finding_id == finding_id]
    assert matches, f"finding {finding_id} missing from payload"
    value = matches[0].metric_value
    assert isinstance(value, dict) and metric_key in value
    assert member in value[metric_key], f"{member} not in {metric_key}: {value[metric_key]}"


def run_end_to_end(case: dict[str, Any]) -> tuple[DatasetProfile, RoutingDecision, Any]:
    """Profile -> route (twice, fresh routers) -> orchestrate. All must succeed."""
    rows = case["rows"]
    metadata = case.get("metadata")

    profile = profile_tabular_data(case["name"], rows, metadata=metadata)
    assert_profile_sane(profile, expected_rows=case.get("row_count"))

    decision1 = DomainRouterClassifier().route(profile)
    assert_decision_sane(decision1, expected=case.get("expected"))

    decision2 = DomainRouterClassifier().route(profile)
    assert decision2.primary_industry == decision1.primary_industry
    assert decision2.confidence == decision1.confidence
    assert decision2.scores == decision1.scores

    orchestrator = HarnessOrchestrator()
    if case.get("use_profile_request"):
        request = OrchestrationRequest(dataset_name=case["name"], profile=profile)
    else:
        request = OrchestrationRequest(dataset_name=case["name"], rows=rows, metadata=metadata)
    response = orchestrator.orchestrate(request)
    assert_response_sane(response, decision1)

    for extra_check in case.get("checks", []):
        extra_check(profile, decision1, response)

    return profile, decision1, response


# --------------------------------------------------------------------------------------
# Per-case extra checks (plain functions: assert statements are not expressions)
# --------------------------------------------------------------------------------------


def _check_empty(profile, decision, response) -> None:
    assert profile.columns == []
    assert decision.confidence == 0.0
    empty_gate = [
        g for g in response.primary_harness.gate_results
        if g.gate_id == "gen_gate_empty_or_constant"
    ]
    assert empty_gate and empty_gate[0].passed is False


def _check_single_row_banking(profile, decision, response) -> None:
    assert profile.get_column("loan_amnt").dtype == "numeric"


def _check_single_column(profile, decision, response) -> None:
    assert len(profile.columns) == 1
    assert profile.columns[0].dtype == "numeric"


def _check_all_null(profile, decision, response) -> None:
    assert all(c.null_ratio == 1.0 for c in profile.columns)
    assert all(c.unique_count == 0 for c in profile.columns)


def _check_duplicate_case(profile, decision, response) -> None:
    assert profile.column_count == 4
    # Exact-name lookup must stay case-sensitive first.
    assert profile.get_column("ID").sample_values[0] == 1
    assert profile.get_column("id").sample_values[0] == 10


def _check_camelcase_banking(profile, decision, response) -> None:
    assert profile.get_column("LoanAmnt").dtype == "numeric"
    assert "status" in profile.get_column("LoanStatus").semantic_tags


def _check_unicode(profile, decision, response) -> None:
    assert [c.name for c in profile.columns] == ["客户_id", "café_revenue", "сумма_₽", "データ種別"]
    assert profile.get_column("café_revenue").dtype == "numeric"
    assert profile.get_column("客户_id").dtype in {"identifier", "categorical"}


def _check_mixed_types(profile, decision, response) -> None:
    score_col = profile.get_column("score")
    assert score_col.null_ratio == 0.375
    assert score_col.dtype == "categorical"
    assert "abc" in score_col.sample_values


def _check_constant_banking(profile, decision, response) -> None:
    assert profile.get_column("int_rate").unique_count == 1
    assert profile.get_column("state_code").unique_count == 1
    _finding_has(
        response.primary_harness,
        "sota_stat_entropy_and_cardinality_audit",
        "zero_entropy_constant_columns",
        "int_rate",
    )


def _check_wide_60(profile, decision, response) -> None:
    assert profile.column_count == 60


def _check_high_cardinality(profile, decision, response) -> None:
    txn = profile.get_column("transaction_id")
    assert txn.unique_count == 8 == profile.row_count
    assert txn.dtype == "identifier"
    assert "identifier" in txn.semantic_tags
    _finding_has(
        response.primary_harness,
        "sota_stat_entropy_and_cardinality_audit",
        "unique_key_identifier_columns",
        "transaction_id",
    )


def _check_datetime_formats(profile, decision, response) -> None:
    assert profile.get_column("ds").dtype == "datetime"
    assert "temporal" in profile.get_column("ds").semantic_tags
    assert profile.get_column("y").dtype == "numeric"


def _check_sentinels(profile, decision, response) -> None:
    loan_col = profile.get_column("loan_amnt")
    assert loan_col.null_ratio == 0.625
    assert loan_col.dtype == "numeric"
    assert loan_col.unique_count == 3


def _check_booleans(profile, decision, response) -> None:
    assert profile.get_column("flag_int").dtype == "numeric"
    assert profile.get_column("flag_word").dtype == "boolean"
    assert profile.get_column("flag_yes").dtype == "boolean"
    assert profile.get_column("flag_bool").dtype == "boolean"
    assert profile.get_column("flag_zero").dtype == "numeric"
    assert profile.get_column("flag_zero").unique_count == 1


def _check_ambig_bank_ecom(profile, decision, response) -> None:
    assert decision.scores["banking"] >= 0.45
    assert decision.scores["ecommerce"] >= 0.45


def _check_ambig_health_hr(profile, decision, response) -> None:
    assert decision.scores["hr"] >= 0.45
    assert decision.scores["healthcare"] >= 0.45


def _check_ambig_acct_sc(profile, decision, response) -> None:
    assert decision.scores["accounting"] >= 0.45
    assert decision.scores["supply_chain"] >= 0.45


def _check_ambig_ecom_sc(profile, decision, response) -> None:
    assert decision.scores["supply_chain"] >= 0.45
    assert decision.scores["ecommerce"] >= 0.45


def _check_near_miss(profile, decision, response) -> None:
    # Regression guard: 'emploee_id' must NOT be tagged rate_or_ratio via 'oee' substring.
    assert "rate_or_ratio" not in profile.get_column("emploee_id").semantic_tags
    assert "identifier" in profile.get_column("emploee_id").semantic_tags


def _check_long_strings(profile, decision, response) -> None:
    memo = profile.get_column("memo_text")
    assert memo.dtype == "text"
    assert len(memo.sample_values) == 5


def _check_negative_values(profile, decision, response) -> None:
    assert profile.get_column("unitprice").dtype == "numeric"
    assert profile.get_column("quantity").dtype == "numeric"


def _check_extreme_magnitudes(profile, decision, response) -> None:
    assert profile.get_column("loan_amnt").dtype == "numeric"
    assert len(response.primary_harness.real_data_findings) >= 1
    # Full payload must remain JSON-serializable (inf-safe).
    assert json.loads(response.primary_harness.model_dump_json())


def _check_metadata_columns(profile, decision, response) -> None:
    assert profile.column_count == 3
    # Zero rows => zero nulls by design (null_ratio is null_count/row_count).
    assert all(c.null_ratio == 0.0 for c in profile.columns)
    assert all(c.unique_count == 0 for c in profile.columns)
    assert profile.get_column("amount").dtype == "numeric"
    assert profile.get_column("date").dtype == "datetime"
    assert profile.get_column("customer_id").dtype == "identifier"


def _check_single_datetime(profile, decision, response) -> None:
    assert profile.get_column("date").dtype == "datetime"
    assert "temporal" in profile.get_column("date").semantic_tags


def _check_ragged(profile, decision, response) -> None:
    assert profile.get_column("borrower").null_ratio == 0.75
    assert profile.get_column("is_default").null_ratio == 0.25
    assert profile.get_column("loan_amnt").null_ratio == 0.25


def _check_non_string_keys(profile, decision, response) -> None:
    assert profile.column_count == 2
    assert profile.columns[0].name == "1"
    assert profile.get_column("1").dtype == "numeric"
    assert profile.get_column("1").sample_values == [5, 6]
    assert profile.get_column("b").sample_values == ["x", "y"]


# --------------------------------------------------------------------------------------
# The 27 core edge datasets
# --------------------------------------------------------------------------------------

CORE_EDGE_DATASETS: list[dict[str, Any]] = [
    # 1) Completely empty dataset.
    {
        "name": "edge_empty_rows",
        "rows": [],
        "expected": IndustryType.GENERAL,
        "row_count": 0,
        "checks": [_check_empty],
    },
    # 2) Single row, single meaningless column.
    {
        "name": "edge_single_row_minimal",
        "rows": [{"x": 1}],
        "expected": IndustryType.GENERAL,
        "row_count": 1,
    },
    # 3) Single row that is unmistakably banking.
    {
        "name": "edge_single_row_banking",
        "rows": [{"loan_amnt": 5000, "int_rate": 12.5, "is_default": 1}],
        "expected": IndustryType.BANKING,
        "row_count": 1,
        "checks": [_check_single_row_banking],
    },
    # 4) Single column dataset.
    {
        "name": "edge_single_column",
        "rows": [{"value": i} for i in range(8)],
        "expected": IndustryType.GENERAL,
        "row_count": 8,
        "checks": [_check_single_column],
    },
    # 5) Every column entirely null.
    {
        "name": "edge_all_null_columns",
        "rows": [{"amount": None, "date": None, "customer_id": None} for _ in range(8)],
        "expected": IndustryType.GENERAL,
        "row_count": 8,
        "checks": [_check_all_null],
    },
    # 6) Duplicate column names differing only by case.
    {
        "name": "edge_duplicate_case_columns",
        "rows": [
            {"ID": i, "id": i * 10, "Amount": i * 100.0, "amount": i * 200.0}
            for i in range(1, 9)
        ],
        "expected": IndustryType.GENERAL,
        "row_count": 8,
        "checks": [_check_duplicate_case],
    },
    # 7) camelCase keyword variants must still tokenize to domain keywords.
    {
        "name": "edge_camelcase_banking",
        "rows": [
            {
                "LoanAmnt": 15000.0 + i,
                "IntRate": 11.0 + i,
                "FicoRangeLow": 680 + i,
                "LoanStatus": i % 2,
            }
            for i in range(10)
        ],
        "expected": IndustryType.BANKING,
        "row_count": 10,
        "checks": [_check_camelcase_banking],
    },
    # 8) Unicode / non-ASCII column names.
    {
        "name": "edge_unicode_columns",
        "rows": [
            {
                "客户_id": f"C{i}",
                "café_revenue": 100.0 + i,
                "сумма_₽": 200 + i,
                "データ種別": f"種別{i}",
            }
            for i in range(8)
        ],
        "expected": IndustryType.GENERAL,
        "row_count": 8,
        "checks": [_check_unicode],
    },
    # 9) Mixed int/str/None inside a single column.
    {
        "name": "edge_mixed_types_column",
        "rows": [
            {"score": v, "bucket": f"b{i}"}
            for i, v in enumerate([1, "2", None, "abc", 3.5, "", "N/A", 1])
        ],
        "expected": IndustryType.GENERAL,
        "row_count": 8,
        "checks": [_check_mixed_types],
    },
    # 10) Constant columns riding on an otherwise-banking dataset.
    {
        "name": "edge_constant_columns_banking",
        "rows": [
            {
                "loan_id": f"L{i}",
                "loan_amnt": 10000.0 + i * 100,
                "int_rate": 12.5,
                "fico_range_low": 700,
                "state_code": "CA",
                "is_default": i % 2,
            }
            for i in range(10)
        ],
        "expected": IndustryType.BANKING,
        "row_count": 10,
        "checks": [_check_constant_banking],
    },
    # 11) 60-column wide dataset (40 generic + 20 banking).
    {
        "name": "edge_wide_60_columns",
        "rows": [
            {
                **{f"f{j}": j * i + 1 for j in range(40)},
                "loan_amnt": 1000.0 + i,
                "int_rate": 5.0 + i,
                "fico_range_low": 650 + i,
                "dti": 10.0 + i,
                "installment": 100.0 + i,
                "recoveries": float(i),
                "delinquency": i % 3,
                "credit_history": 3 + i,
                "is_default": i % 2,
                "principal": 500.0 + i,
                "ltv": 70.0 + i,
                "grade": "B",
                "emp_length": 5 + i,
                "annual_inc": 50000.0 + i,
                "purpose": "debt",
                "zip_code": f"1000{i}",
                "addr_state": "NY",
                "policy_code": 1,
                "acc_now_delinq": i % 2,
                "tot_cur_bal": 1000.0 * (i + 1),
            }
            for i in range(10)
        ],
        "expected": IndustryType.BANKING,
        "row_count": 10,
        "checks": [_check_wide_60],
    },
    # 12) High-cardinality ID: every value unique.
    {
        "name": "edge_high_cardinality_id",
        "rows": [
            {
                "transaction_id": f"TXN-{i}-{'a' * (i % 3)}",
                "transaction_amt": 40.0 + i * 3,
                "card1": 100 + i,
                "product_cd": "W" if i % 2 else "H",
                "is_fraud": 1 if i in (3, 7) else 0,
            }
            for i in range(8)
        ],
        "expected": IndustryType.BANKING,
        "row_count": 8,
        "checks": [_check_high_cardinality],
    },
    # 13) Datetime strings in multiple formats (ISO, slash, objects, periods, tz).
    {
        "name": "edge_datetime_multiformat",
        "rows": [
            {"ds": v, "y": 100 + i, "store_id": i % 2, "item_id": 10 + (i % 3)}
            for i, v in enumerate(
                [
                    "2025-01-01",
                    "2025/01/08",
                    datetime(2025, 1, 15),
                    "2025-01-22T08:00:00",
                    "01/29/2025",
                    "2025-02-05T08:00:00Z",
                    "2025-02",
                    "2025Q1",
                ]
            )
        ],
        "expected": IndustryType.TIMESERIES,
        "row_count": 8,
        "checks": [_check_datetime_formats],
    },
    # 14) String null sentinels vs real None.
    {
        "name": "edge_sentinel_strings_vs_none",
        "rows": [
            {"loan_amnt": v, "int_rate": rate, "is_default": flag}
            for v, rate, flag in [
                (15000.0, 12.5, 0),
                ("N/A", "nan", 1),
                (22000.0, 22.9, 1),
                ("null", "N/A", 0),
                (None, None, None),
                ("NaN", "null", 1),
                ("-", 15.0, 0),
                (31000.0, 9.9, 0),
            ]
        ],
        "expected": IndustryType.BANKING,
        "row_count": 8,
        "checks": [_check_sentinels],
    },
    # 15) Booleans encoded as 0/1, 'True'/'False', 'yes'/'no', and real bools.
    {
        "name": "edge_boolean_encodings",
        "rows": [
            {
                "flag_int": i % 2,
                "flag_word": "True" if i % 2 else "False",
                "flag_yes": "yes" if i % 3 else "no",
                "flag_bool": bool(i % 2),
                "flag_zero": 0,
            }
            for i in range(8)
        ],
        "expected": IndustryType.GENERAL,
        "row_count": 8,
        "checks": [_check_booleans],
    },
    # 16) Cross-domain AMBIGUOUS: banking fraud + e-commerce order/refund columns.
    {
        "name": "edge_ambiguous_banking_ecommerce",
        "rows": [
            {
                "order_id": f"ORD-{i}",
                "transaction_amt": 120.0 + i * 10,
                "is_fraud": 1 if i in (2, 6) else 0,
                "refund_amount": 20.0 + i,
                "card": f"card{i}",
                "chargeback": 1 if i == 6 else 0,
            }
            for i in range(8)
        ],
        "expected": {IndustryType.BANKING, IndustryType.ECOMMERCE},
        "row_count": 8,
        "checks": [_check_ambig_bank_ecom],
    },
    # 17) Cross-domain AMBIGUOUS: occupational health (HR + healthcare).
    {
        "name": "edge_ambiguous_healthcare_hr",
        "rows": [
            {
                "employee_id": f"E{i:03d}",
                "heart_rate": 60 + i,
                "sbp": 110 + i,
                "department": "OPS" if i % 2 else "HR",
                "tenure_years": 1 + (i % 5),
                "engagement_score": 3 + (i % 4),
            }
            for i in range(10)
        ],
        "expected": {IndustryType.HR, IndustryType.HEALTHCARE},
        "row_count": 10,
        "checks": [_check_ambig_health_hr],
    },
    # 18) Cross-domain AMBIGUOUS: AP three-way match (accounting + supply chain).
    {
        "name": "edge_ambiguous_accounting_supply_chain",
        "rows": [
            {
                "voucher_id": f"V{i}",
                "po_amount": 500.0 * (i + 1),
                "grn_amount": 480.0 * (i + 1),
                "invoice_amount": 520.0 * (i + 1),
                "warehouse_id": f"W{i % 3}",
                "supplier_id": f"S{i % 4}",
            }
            for i in range(8)
        ],
        "expected": {IndustryType.ACCOUNTING, IndustryType.SUPPLY_CHAIN},
        "row_count": 8,
        "checks": [_check_ambig_acct_sc],
    },
    # 19) Cross-domain AMBIGUOUS: e-commerce orders fulfilled from warehouses.
    {
        "name": "edge_ambiguous_ecommerce_supply_chain",
        "rows": [
            {
                "order_id": f"ORD-{i}",
                "sku_id": f"SKU-{i}",
                "warehouse_id": f"WH-{i % 2}",
                "on_hand_inventory": 50 + i,
                "unit_price": 9.99 + i,
                "lead_time_days": 3 + (i % 4),
            }
            for i in range(8)
        ],
        "expected": {IndustryType.SUPPLY_CHAIN, IndustryType.ECOMMERCE},
        "row_count": 8,
        "checks": [_check_ambig_ecom_sc],
    },
    # 20) Near-miss keyword spellings — must not crash, must stay deterministic.
    {
        "name": "edge_near_miss_spellings",
        "rows": [
            {
                "laon_amnt": 15000.0 + i,
                "emploee_id": f"E{i}",
                "tranaction_id": f"T{i}",
                "credut_score": 600 + i,
                "hert_rate": 60 + i,
                "harnesse_income": 40000.0 + i,
            }
            for i in range(8)
        ],
        # No expected industry: typo'd columns must simply not crash the router.
        "checks": [_check_near_miss],
    },
    # 21) Very long string values (text inference path).
    {
        "name": "edge_very_long_strings",
        "rows": [
            {
                "memo_text": ("lorem ipsum dolor sit amet " * (40 + i * 5))[: 2000 + i * 100],
                "id": i,
                "value": float(i),
            }
            for i in range(6)
        ],
        "expected": IndustryType.GENERAL,
        "row_count": 6,
        "checks": [_check_long_strings],
    },
    # 22) Negative numbers where unexpected (price/quantity below zero).
    {
        "name": "edge_negative_values",
        "rows": [
            {
                "stockcode": f"SKU{i}",
                "invoiceno": f"INV{i}",
                "unitprice": -49.99 - i,
                "quantity": -(i + 1),
                "customerid": f"C{i}",
            }
            for i in range(8)
        ],
        "expected": IndustryType.ECOMMERCE,
        "row_count": 8,
        "checks": [_check_negative_values],
    },
    # 23) Extreme numeric magnitudes (would overflow `**`-based statistics).
    {
        "name": "edge_extreme_magnitudes",
        "rows": [
            {"loan_amnt": v, "int_rate": rate, "is_default": flag}
            for v, rate, flag in [
                (1e300, 5.0, 1),
                (-1e300, 5.5, 0),
                (5e299, 6.0, 1),
                (-5e299, 6.5, 0),
                (1e-300, 7.0, 0),
                (-1e-300, 7.5, 1),
                (1e300, 8.0, 0),
                (-1e300, 8.5, 1),
            ]
        ],
        "expected": IndustryType.BANKING,
        "row_count": 8,
        "checks": [_check_extreme_magnitudes],
    },
    # 24) No rows at all — schema supplied only via metadata.
    {
        "name": "edge_metadata_columns_only",
        "rows": [],
        "metadata": {"columns": ["amount", "date", "customer_id"]},
        "expected": IndustryType.GENERAL,
        "row_count": 0,
        "checks": [_check_metadata_columns],
    },
    # 25) Single datetime column.
    {
        "name": "edge_single_datetime_column",
        "rows": [{"date": f"2025-01-{day:02d}"} for day in range(1, 9)],
        "expected": IndustryType.GENERAL,
        "row_count": 8,
        "checks": [_check_single_datetime],
    },
    # 26) Ragged rows (different keys per row).
    {
        "name": "edge_ragged_rows",
        "rows": [
            {"loan_id": "L1", "loan_amnt": 100.0, "int_rate": 5.0},
            {"loan_id": "L2", "loan_amnt": 200.0, "int_rate": 6.0, "is_default": 0},
            {"loan_amnt": 150.0, "borrower": "x", "is_default": 1},
            {"loan_id": "L4", "is_default": 0},
        ],
        "expected": IndustryType.BANKING,
        "row_count": 4,
        "checks": [_check_ragged],
    },
    # 27) Non-string dict keys (integer keys) — historically a TypeError crash.
    {
        "name": "edge_non_string_keys",
        "rows": [{1: 5, "b": "x"}, {1: 6, "b": "y"}],
        "expected": IndustryType.GENERAL,
        "row_count": 2,
        "use_profile_request": True,
        "checks": [_check_non_string_keys],
    },
]


@pytest.mark.parametrize("case", CORE_EDGE_DATASETS, ids=lambda c: c["name"])
def test_core_edge_dataset_end_to_end(case: dict[str, Any]) -> None:
    """Every edge dataset must profile, route (exactly one industry), and orchestrate."""
    run_end_to_end(case)


def test_core_edge_dataset_count_meets_brief() -> None:
    """The core benchmark must keep >= 20 edge datasets in the matrix."""
    assert len(CORE_EDGE_DATASETS) >= 20


# --------------------------------------------------------------------------------------
# 2000-row performance sanity check
# --------------------------------------------------------------------------------------


def _build_uci_online_retail_rows(n: int) -> list[dict[str, Any]]:
    countries = ["UK", "France", "Germany", "Spain"]
    products = ["WHITE MUG", "RED LAMP", "BLUE BOWL", "GREEN PLANT POT"]
    return [
        {
            "invoiceno": f"INV{i:06d}",
            "stockcode": f"SKU{i % 400:04d}",
            "description": products[i % 4],
            "quantity": (i % 12) + 1,
            "invoicedate": f"2025-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}",
            "unitprice": round(0.42 + (i % 90) * 0.17, 2),
            "customerid": f"C{i % 300:04d}",
            "country": countries[i % 4],
        }
        for i in range(n)
    ]


def test_core_perf_2000_rows_profiles_routes_compiles_under_10s() -> None:
    """profile_tabular_data + routing + full payload compile on 2000 rows must be < 10s."""
    rows = _build_uci_online_retail_rows(2000)

    started = time.perf_counter()
    profile = profile_tabular_data("uci_online_retail_2000", rows)
    assert_profile_sane(profile, expected_rows=2000)
    assert profile.column_count == 8

    decision = DomainRouterClassifier().route(profile)
    assert_decision_sane(decision, expected=IndustryType.ECOMMERCE)

    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="uci_online_retail_2000", rows=rows)
    )
    assert_response_sane(response, decision)
    elapsed = time.perf_counter() - started

    assert elapsed < 10.0, f"2000-row pipeline took {elapsed:.2f}s (budget 10s)"


# --------------------------------------------------------------------------------------
# Profiler unit batteries
# --------------------------------------------------------------------------------------


def test_core_parse_dirty_numeric_battery() -> None:
    assert parse_dirty_numeric("$1,250.50") == 1250.5
    assert parse_dirty_numeric("(450.00)") == -450.0
    assert parse_dirty_numeric("($2,500.75)") == -2500.75
    assert parse_dirty_numeric("-$1,000") == -1000.0
    assert parse_dirty_numeric("+$42") == 42.0
    assert parse_dirty_numeric("45%") == 45.0
    assert parse_dirty_numeric("1e5") == 100000.0
    assert parse_dirty_numeric(" 1,234.56 ") == 1234.56
    assert parse_dirty_numeric("1,000,000") == 1000000.0
    assert parse_dirty_numeric("(50)") == -50.0
    assert parse_dirty_numeric("€42") == 42.0
    assert parse_dirty_numeric(42) == 42.0
    assert parse_dirty_numeric(4.5) == 4.5
    assert parse_dirty_numeric(-7) == -7.0
    for bad in (
        None,
        "",
        "   ",
        "N/A",
        "na",
        "nan",
        "NaN",
        "None",
        "null",
        "NULL",
        "-",
        "--",
        "nil",
        "missing",
        "0x10",
        "1.2.3",
        "((100))",
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        [1, 2],
        {"a": 1},
    ):
        assert parse_dirty_numeric(bad) is None, f"parse_dirty_numeric({bad!r}) must be None"


def test_core_is_null_battery() -> None:
    for null_val in (None, float("nan"), float("inf"), float("-inf"), "", "  ", "N/A", "n/a", "NULL", "Nil", "-", "--"):
        assert _is_null(null_val) is True, f"_is_null({null_val!r}) must be True"
    for live_val in (0, 0.0, False, True, "0", "false", [], {}, b"nan", "n/a.", "N/A!", 42):
        assert _is_null(live_val) is False, f"_is_null({live_val!r}) must be False"


def test_core_numpy_scalars_profile_as_numeric() -> None:
    numpy = pytest.importorskip("numpy")
    rows = [
        {"a": numpy.int64(3), "b": numpy.float64(2.5)},
        {"a": numpy.int64(4), "b": numpy.float64(1.5)},
    ]
    profile = profile_tabular_data("numpy_scalars", rows)
    assert profile.get_column("a").dtype == "numeric"
    assert profile.get_column("b").dtype == "numeric"
    assert parse_dirty_numeric(numpy.float64("nan")) is None
    assert _is_null(numpy.float64("nan")) is True
    assert _is_null(numpy.int64(0)) is False


# --------------------------------------------------------------------------------------
# sota_stats robustness (crash regressions)
# --------------------------------------------------------------------------------------


def test_core_sota_stats_extreme_magnitudes_no_overflow_crash() -> None:
    rows = [
        {"a": 1e300, "b": -1e300, "t": 1},
        {"a": -1e300, "b": 1e300, "t": 0},
        {"a": 5e299, "b": 0.0, "t": 1},
    ]
    profile = profile_tabular_data("extreme_magnitudes", rows)
    findings = compute_sota_statistical_findings(profile, rows)  # must not raise
    assert isinstance(findings, list) and findings


def test_core_sota_stats_single_row_and_constant_columns() -> None:
    single = profile_tabular_data("single", [{"a": 1.0}])
    assert isinstance(compute_sota_statistical_findings(single, [{"a": 1.0}]), list)

    const_rows = [{"a": 5.0, "b": float(i)} for i in range(3)]
    const_profile = profile_tabular_data("constant", const_rows)
    findings = compute_sota_statistical_findings(const_profile, const_rows)
    entropy = [f for f in findings if f.finding_id == "sota_stat_entropy_and_cardinality_audit"]
    assert entropy and "a" in entropy[0].metric_value["zero_entropy_constant_columns"]


def test_core_sota_stats_junk_sample_rows() -> None:
    profile = profile_tabular_data("junk_rows", [{"amount": 1.0}, {"amount": 2.0}])
    findings = compute_sota_statistical_findings(
        profile, [None, "junk", 42, [], {"amount": 5.0}]
    )
    assert isinstance(findings, list)  # must not raise on non-dict sample rows


def test_core_general_fallback_harness_tolerates_junk_sample_rows() -> None:
    profile = profile_tabular_data("junk_rows", [{"amount": 1.0}, {"amount": 2.0}])
    payload = GeneralFallbackHarness().build_harness_payload(
        profile, sample_rows=[None, "junk", 42, [], {"amount": 3.0}]
    )
    numeric = [f for f in payload.real_data_findings if f.finding_id == "gen_finding_numeric_summary"]
    assert numeric and numeric[0].metric_value == 3.0


# --------------------------------------------------------------------------------------
# Router / orchestrator behavior tests
# --------------------------------------------------------------------------------------


class _StubHarness(BaseIndustryHarness):
    """Minimal concrete harness used only for router tie-break tests."""

    def __init__(self, industry: IndustryType, affinity: float) -> None:
        self.industry = industry
        self._affinity = affinity

    def detect_affinity(self, profile: DatasetProfile) -> float:
        return self._affinity

    def detect_sub_domain(self, profile: DatasetProfile) -> str:
        return "stub_sub_domain"

    def get_field_guidance(self, profile: DatasetProfile):
        return [], []

    def get_analysis_angles(self, profile: DatasetProfile, sub_domain: str):
        return []

    def get_quality_gates(self, sub_domain: str):
        return []

    def evaluate_quality_gates(self, profile, sample_rows=None):
        return []

    def get_competition_insights(self, sub_domain: str):
        return []

    def get_step_by_step_workflow(self, sub_domain: str):
        return ["1. Stub step."]


def test_core_router_resolves_exact_affinity_ties_deterministically() -> None:
    banking = _StubHarness(IndustryType.BANKING, 0.55)
    hr = _StubHarness(IndustryType.HR, 0.55)
    profile = profile_tabular_data("tie_probe", [{"x": 1}, {"x": 2}])

    decision = DomainRouterClassifier(harnesses=[banking, hr]).route(profile)
    # Tie resolved by stable insertion order — no crash, exactly one industry.
    assert decision.primary_industry == IndustryType.BANKING
    assert decision.confidence == pytest.approx(0.55)
    assert IndustryType.HR in decision.secondary_industries
    assert decision.is_multi_perspective is True

    decision_again = DomainRouterClassifier(harnesses=[banking, hr]).route(profile)
    assert decision_again.primary_industry == decision.primary_industry


def test_core_router_with_no_harnesses_routes_to_general() -> None:
    profile = profile_tabular_data("nothing", [{"x": 1}])
    decision = DomainRouterClassifier(harnesses=[]).route(profile)
    assert decision.primary_industry == IndustryType.GENERAL
    assert decision.scores == {}


def test_core_score_all_industries_helper() -> None:
    profile = profile_tabular_data("empty_probe", [])
    scores = score_all_industries(profile)
    assert set(scores.keys()) == {ind.value for ind in ALL_SPECIALIZED_INDUSTRIES}
    assert all(v == 0.0 for v in scores.values())


def test_core_orchestrator_honors_sample_rows_alias() -> None:
    """`sample_rows` was documented but silently ignored; it must drive the pipeline."""
    rows = [
        {"loan_amnt": 15000.0 + i, "int_rate": 10.0 + i, "is_default": i % 2}
        for i in range(6)
    ]
    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="alias_probe", rows=[], sample_rows=rows)
    )
    assert response.routing_decision.primary_industry == IndustryType.BANKING
    assert response.primary_harness.dataset_profile.row_count == 6


def test_core_orchestrator_force_industry_never_crashes() -> None:
    rows = [
        {"loan_amnt": 15000.0 + i, "int_rate": 10.0 + i, "is_default": i % 2}
        for i in range(6)
    ]
    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(
            dataset_name="forced", rows=rows, force_industry=IndustryType.HEALTHCARE
        )
    )
    assert response.routing_decision.primary_industry == IndustryType.HEALTHCARE
    assert_payload_sane(
        response.primary_harness,
        {IndustryType.HEALTHCARE, IndustryType.GENERAL},
    )


# --------------------------------------------------------------------------------------
# FastAPI surface (router + orchestrator apps)
# --------------------------------------------------------------------------------------


def test_core_router_api_endpoints() -> None:
    health = router_client.get("/health")
    assert health.status_code == 200
    registered = health.json()["registered_industries"]
    for ind in ALL_SPECIALIZED_INDUSTRIES:
        assert ind.value in registered

    industries = router_client.get("/industries")
    assert industries.status_code == 200

    profiled = router_client.post(
        "/profile",
        json={
            "dataset_name": "api_probe",
            "metadata": {"columns": ["amount", "date", "customer_id"]},
        },
    )
    assert profiled.status_code == 200
    assert profiled.json()["column_count"] == 3

    routed = router_client.post(
        "/route",
        json={
            "dataset_name": "api_probe",
            "rows": [
                {"loan_amnt": 1000.0, "int_rate": 5.0, "is_default": 0},
                {"loan_amnt": 2000.0, "int_rate": 6.0, "is_default": 1},
            ],
        },
    )
    assert routed.status_code == 200
    assert routed.json()["primary_industry"] == "banking"

    missing = router_client.post("/route", json={"dataset_name": "api_probe"})
    assert missing.status_code == 400


def test_core_orchestrator_api_endpoints() -> None:
    health = orchestrator_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    rows = [
        {"loan_amnt": 15000.0 + i, "int_rate": 10.0 + i, "is_default": i % 2}
        for i in range(4)
    ]
    aliased = orchestrator_client.post(
        "/orchestrate",
        json={"dataset_name": "alias_api_probe", "rows": [], "sample_rows": rows},
    )
    assert aliased.status_code == 200
    assert aliased.json()["routing_decision"]["primary_industry"] == "banking"

    analyze = orchestrator_client.post(
        "/analyze",
        json={"dataset_name": "analyze_probe", "rows": rows},
    )
    assert analyze.status_code == 200
    assert "combined_system_prompt" in analyze.json()

    empty = orchestrator_client.post(
        "/orchestrate", json={"dataset_name": "empty_probe", "rows": []}
    )
    assert empty.status_code == 400


def test_core_orchestration_response_serializes_to_json() -> None:
    rows = [
        {"loan_amnt": 15000.0 + i, "int_rate": 10.0 + i, "is_default": i % 2}
        for i in range(4)
    ]
    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="json_probe", rows=rows)
    )
    payload = response.model_dump_json()
    assert json.loads(payload)["routing_decision"]["primary_industry"] == "banking"


# ======================================================================================
# ROUND 2 — consolidated core change requests (AUROC leakage screen, universal
# statistical findings, profiler token fixes, router keyword additions).
# ======================================================================================


def _leaky_rows(n: int = 200) -> list[dict[str, Any]]:
    """Feature = 10*target + noise -> single-feature AUROC ~1.0 (hard leakage)."""
    rng = random.Random(7)
    return [
        {
            "leaky_score": 10.0 * (i % 2) + rng.random(),
            "clean_score": rng.random() * 100.0,
            "cust_age": 20 + (i * 7) % 40,
            "is_default": i % 2,
        }
        for i in range(n)
    ]


def _clean_rows(n: int = 200) -> list[dict[str, Any]]:
    rng = random.Random(11)
    return [
        {
            "feature_a": rng.random() * 100.0,
            "feature_b": rng.random() * 100.0,
            "is_default": i % 2,
        }
        for i in range(n)
    ]


def _findings_by_id(profile: DatasetProfile, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {f.finding_id: f for f in compute_sota_statistical_findings(profile, rows)}


def test_wide_collinearity_cap_keeps_all_features_in_target_scan() -> None:
    rng = random.Random(9)
    rows = []
    for i in range(60):
        row = {f"feature_{j:03d}": rng.random() for j in range(101)}
        row["feature_019"] = i % 2 + rng.random() * .01
        row["is_default"] = i % 2
        rows.append(row)
    profile = profile_tabular_data("wide_leakage_probe", rows)
    finding = _findings_by_id(profile, rows)["sota_stat_collinearity_and_target_leakage"].metric_value
    assert finding["collinearity_columns_available"] == 101
    assert finding["collinearity_columns_evaluated"] == 96
    assert finding["top_feature_target_pair"] == "feature_019 -> is_default"


def test_core_auroc_leakage_screen_fires_on_leaky_feature() -> None:
    rows = _leaky_rows(200)
    profile = profile_tabular_data("auroc_leakage_probe", rows)
    findings = _findings_by_id(profile, rows)
    finding = findings.get("core_stat_target_leakage_auroc")
    assert finding is not None, "leaky feature (AUROC ~1.0) must fire the leakage screen"
    assert finding.severity == "critical"
    top = finding.metric_value["top_offender"]
    assert top["feature"] == "leaky_score"
    assert top["target"] == "is_default"
    assert top["auroc"] > 0.95
    assert top["direction"] == "high_feature_values_predict_positive_class"
    assert set(finding.affected_columns) == {"leaky_score", "is_default"}
    assert "drop" in finding.recommended_action.lower()


def test_core_auroc_leakage_screen_end_to_end_reaches_payload() -> None:
    rows = _leaky_rows(200)
    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="auroc_leakage_probe", rows=rows)
    )
    assert response.routing_decision.primary_industry == IndustryType.BANKING
    matches = [
        f for f in response.primary_harness.real_data_findings
        if f.finding_id == "core_stat_target_leakage_auroc"
    ]
    assert matches and matches[0].severity == "critical"


def test_core_auroc_leakage_screen_silent_on_clean_feature() -> None:
    rows = _clean_rows(200)
    findings = _findings_by_id(profile_tabular_data("auroc_clean_probe", rows), rows)
    assert "core_stat_target_leakage_auroc" not in findings
    # Row guard: a 20-row dataset (swarm-domain scale) never fires even when leaky.
    small = _leaky_rows(20)
    small_findings = _findings_by_id(profile_tabular_data("auroc_small_probe", small), small)
    assert "core_stat_target_leakage_auroc" not in small_findings


def test_core_class_imbalance_screen() -> None:
    rare = [{"v": float(i), "is_fraud": 1 if i < 2 else 0} for i in range(50)]
    findings = _findings_by_id(profile_tabular_data("imbalance_probe", rare), rare)
    finding = findings.get("core_stat_class_imbalance")
    assert finding is not None
    assert finding.severity == "warning"
    assert finding.metric_value["imbalanced_targets"][0]["minority_share"] == 0.04

    balanced = [{"v": float(i), "is_fraud": i % 2} for i in range(50)]
    assert "core_stat_class_imbalance" not in _findings_by_id(
        profile_tabular_data("balanced_probe", balanced), balanced
    )
    # n < 40 guard keeps swarm-scale datasets untouched.
    tiny_rare = [{"v": float(i), "is_fraud": 1 if i < 1 else 0} for i in range(30)]
    assert "core_stat_class_imbalance" not in _findings_by_id(
        profile_tabular_data("tiny_imbalance_probe", tiny_rare), tiny_rare
    )


def test_core_zero_inflation_screen() -> None:
    rows = [{"spend": 0.0 if i % 10 < 7 else float(i), "k": i} for i in range(30)]
    findings = _findings_by_id(profile_tabular_data("zero_inflation_probe", rows), rows)
    finding = findings.get("core_stat_zero_inflation")
    assert finding is not None
    assert finding.severity == "warning"
    assert finding.metric_value["zero_inflated_columns"][0]["column"] == "spend"
    assert finding.metric_value["zero_inflated_columns"][0]["zero_share"] > 0.60

    # n < 25 guard.
    small = [{"spend": 0.0, "k": i} for i in range(12)]
    assert "core_stat_zero_inflation" not in _findings_by_id(
        profile_tabular_data("zero_small_probe", small), small
    )


def test_core_missing_value_column_screen() -> None:
    moderate = [{"a": None if i % 4 == 0 else float(i), "b": float(i)} for i in range(30)]
    moderate_findings = _findings_by_id(
        profile_tabular_data("missing_probe", moderate), moderate
    )
    moderate_finding = moderate_findings.get("core_stat_missing_value_columns")
    assert moderate_finding is not None
    assert moderate_finding.severity == "info"  # 27% nulls -> info

    extreme = [{"a": None if i % 3 < 2 else 1.0, "b": float(i)} for i in range(30)]
    extreme_findings = _findings_by_id(
        profile_tabular_data("missing_extreme_probe", extreme), extreme
    )
    extreme_finding = extreme_findings.get("core_stat_missing_value_columns")
    assert extreme_finding is not None
    assert extreme_finding.severity == "warning"  # 67% nulls -> warning

    # n < 25 guard keeps swarm-scale datasets untouched.
    small = [{"a": None, "b": float(i)} for i in range(12)]
    assert "core_stat_missing_value_columns" not in _findings_by_id(
        profile_tabular_data("missing_small_probe", small), small
    )


def test_core_duplicate_rows_screen() -> None:
    base = [{"k": i, "v": float(i * 3)} for i in range(10)]
    rows = base * 5  # 50 rows, 40 exact duplicates (80%)
    findings = _findings_by_id(profile_tabular_data("duplicate_probe", rows), rows)
    finding = findings.get("core_stat_duplicate_rows")
    assert finding is not None
    assert finding.severity == "warning"
    assert finding.metric_value["duplicate_rows"] == 40
    assert finding.metric_value["ratio"] == 0.8

    # All-constant columns are exempt (degenerate, no analytical duplicate signal).
    constant = [{"flag": 1, "code": "A"}] * 30
    assert "core_stat_duplicate_rows" not in _findings_by_id(
        profile_tabular_data("constant_dup_probe", constant), constant
    )
    # n < 25 guard.
    tiny = [{"k": i, "v": 1.0} for i in range(12)] * 2
    assert "core_stat_duplicate_rows" not in _findings_by_id(
        profile_tabular_data("dup_small_probe", tiny), tiny
    )


def test_core_profiler_round2_token_fixes() -> None:
    rows = [
        {
            "loan_amnt": 1000.0 + i,
            "default_payment_next_month": i % 2,
            "hour": i % 24,
            "minute": (i * 7) % 60,
            "training_hours": 3 + i,
            "journal_entry_id": f"JE-{i}",
            "control_id": f"CTL-{i}",
            "sample_item_id": f"SMP-{i}",
            "close_task_id": f"CLS-{i}",
            "DEATH_EVENT": i % 2,
            "censored_flag": (i + 1) % 2,
            "course_completed": i % 2,
            "certification_passed": (i * 3) % 2,
            "attrition_label": i % 2,
            "fiscal_q": f"2024Q{(i % 4) + 1}",
        }
        for i in range(8)
    ]
    profile = profile_tabular_data("round2_token_probe", rows)

    # loan_amnt must carry the monetary tag (canonical LendingClub money column).
    assert "monetary" in profile.get_column("loan_amnt").semantic_tags
    # A TARGET column must not also be tagged temporal ('month' token trap).
    target_tags = profile.get_column("default_payment_next_month").semantic_tags
    assert "target" in target_tags
    assert "temporal" not in target_tags
    # hour/minute are temporal tokens; 'training_hours' must NOT be temporal.
    assert "temporal" in profile.get_column("hour").semantic_tags
    assert "temporal" in profile.get_column("minute").semantic_tags
    assert "temporal" not in profile.get_column("training_hours").semantic_tags
    # New identifier tokens.
    for ident in ("journal_entry_id", "control_id", "sample_item_id", "close_task_id"):
        assert "identifier" in profile.get_column(ident).semantic_tags
    # New target tokens.
    for tgt in ("DEATH_EVENT", "censored_flag", "course_completed", "certification_passed", "attrition_label"):
        assert "target" in profile.get_column(tgt).semantic_tags
    # Quarterly strings like '2024Q1' parse as datetime/temporal.
    assert profile.get_column("fiscal_q").dtype == "datetime"
    assert "temporal" in profile.get_column("fiscal_q").semantic_tags


def test_core_parse_dirty_numeric_eu_iso_and_real() -> None:
    assert parse_dirty_numeric("1.234,56") == 1234.56  # EU decimal-comma (last separator wins)
    assert parse_dirty_numeric("R$ 1.234,56") == 1234.56
    assert parse_dirty_numeric("R$1.250,00") == 1250.0
    assert parse_dirty_numeric("1.234,56 R$") == 1234.56
    assert parse_dirty_numeric("USD 1,250.50") == 1250.5
    assert parse_dirty_numeric("1,250.50 USD") == 1250.5
    assert parse_dirty_numeric("EUR 1.234,56") == 1234.56
    assert parse_dirty_numeric("BRL 1.234,56") == 1234.56
    # US behavior unchanged.
    assert parse_dirty_numeric("1,234.56") == 1234.56
    assert parse_dirty_numeric("1,000,000") == 1000000.0
    assert parse_dirty_numeric("42,50") == 4250.0  # lone comma stays thousands (banking-consistent)
    assert parse_dirty_numeric("CAT 42") is None  # non-ISO prefix never stripped
    assert parse_dirty_numeric("XYZ") is None


def test_core_router_round2_keywords() -> None:
    router = DomainRouterClassifier()

    hr_rows = [
        {
            "gig_hours": 12.0 + i,
            "contractor_flag": i % 2,
            "hourly_rate": 22.0 + i,
            "layoff_notice": i % 3 == 0,
            "worker_id": f"W{i}",
        }
        for i in range(8)
    ]
    assert router.route(profile_tabular_data("gig_workforce_panel", hr_rows)).primary_industry == IndustryType.HR

    ecom_rows = [
        {
            "nps_score": (i * 9) % 11 - 5,
            "churn_flag": 1 if i in (2, 6) else 0,
            "cohort_month": f"2025-{i % 12 + 1:02d}",
            "user_agent": "Mozilla/5.0",
        }
        for i in range(8)
    ]
    assert (
        router.route(profile_tabular_data("saas_growth_cohorts", ecom_rows)).primary_industry
        == IndustryType.ECOMMERCE
    )

    acct_rows = [
        {
            "sox_control_id": f"SCX-{i}",
            "icfr_deficiency": i % 2,
            "sampling_interval": 2500.0 + i * 10,
            "journal_entry_id": f"JE-{i}",
            "control_test_result": "pass" if i % 2 else "fail",
        }
        for i in range(8)
    ]
    assert (
        router.route(profile_tabular_data("sox_icfr_control_testing", acct_rows)).primary_industry
        == IndustryType.ACCOUNTING
    )

    air_rows = [{"date": f"2025-01-{i + 1:02d}", "pm25": 40.0 + i, "humidity": 55.0 + i} for i in range(8)]
    assert (
        router.route(profile_tabular_data("beijing_pm25_air_quality", air_rows)).primary_industry
        == IndustryType.TIMESERIES
    )

    fx_rows = [
        {"timestamp": f"2025-01-{i + 1:02d}", "exchange_rate": 1.05 + i * 0.01, "close_price": 1.06 + i * 0.01}
        for i in range(8)
    ]
    assert (
        router.route(profile_tabular_data("usd_eur_fx_daily", fx_rows)).primary_industry
        == IndustryType.TIMESERIES
    )


def test_core_router_condition_monitoring_routes_supply_chain_over_timeseries() -> None:
    """CM columns (no rul/time_in_cycles) must keep the dedicated-TS boost off supply-chain data."""
    rows = [
        {
            "bearing_temp_c": 55.0 + i,
            "vibration_rms": 0.8 + i * 0.1,
            "rpm_gauge": 1500 + i,
            "dwell_time_min": 12.0 + i,
            "reefer_temp_c": -18.0 + (i % 3),
        }
        for i in range(8)
    ]
    decision = DomainRouterClassifier().route(
        profile_tabular_data("cold_chain_condition_monitoring", rows)
    )
    assert decision.primary_industry == IndustryType.SUPPLY_CHAIN
    assert decision.scores["timeseries"] < decision.scores["supply_chain"]


def test_core_router_famous_timeseries_dataset_names() -> None:
    router = DomainRouterClassifier()
    famous = ["m5_walmart_demand", "rossmann_store_sales", "favorita_grocery_sales", "pjm_hourly_energy"]
    for name in famous:
        rows = [
            {"date": f"2025-01-{d + 1:02d}", "store_id": d % 3, "value": float(d)}
            for d in range(8)
        ]
        decision = router.route(profile_tabular_data(name, rows))
        assert decision.primary_industry == IndustryType.TIMESERIES, f"{name} -> {decision.scores}"

    markers = [
        ([{"month": f"2025-{m + 1:02d}", "airline_passengers": 120 + m * 10} for m in range(8)], "airline_passengers"),
        ([{"year": 1970 + y, "sunspots": 100 + y % 50} for y in range(8)], "sunspots"),
        ([{"date": "2025-01-01", "wikipedia_page": "Main_Page", "views": 1000}] * 8, "wikipedia"),
    ]
    for rows, _marker in markers:
        decision = router.route(profile_tabular_data("famous_ts_probe", rows))
        assert decision.scores["timeseries"] >= 0.20


def test_core_router_ignores_plain_timestamp_for_ts_boost() -> None:
    """A plain 'timestamp' column alone must never trigger the dedicated-TS boost."""
    rows = [
        {
            "timestamp": f"2025-01-{d + 1:02d}T0{d % 10}:00:00",
            "loan_amnt": 5000.0 + d,
            "int_rate": 5.0 + d,
            "fico_range_low": 680 + d,
            "is_default": d % 2,
        }
        for d in range(8)
    ]
    decision = DomainRouterClassifier().route(profile_tabular_data("payment_events", rows))
    assert decision.primary_industry == IndustryType.BANKING
    assert decision.scores["timeseries"] < decision.scores["banking"]


def test_core_orchestrator_preserves_metadata_with_prebuilt_profile() -> None:
    profile = profile_tabular_data(
        "meta_probe",
        [{"loan_amnt": 100.0, "is_default": 0}, {"loan_amnt": 200.0, "is_default": 1}],
        metadata={"source": "probe"},
    )
    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(profile=profile, metadata={"batch": "b1"})
    )
    meta = response.primary_harness.dataset_profile.metadata
    assert meta.get("source") == "probe"
    assert meta.get("batch") == "b1"


def test_core_orchestrator_caps_finding_rows_at_10k() -> None:
    big_rows = [{"x": float(i), "y": float(i * 2), "z": i % 7} for i in range(10_050)]
    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="big_probe", rows=big_rows)
    )
    payload_profile = response.primary_harness.dataset_profile
    # Profile stays truthful about the full dataset size...
    assert payload_profile.row_count == 10_050
    # ...while findings consumed a capped sample, noted in profile metadata.
    assert payload_profile.metadata.get("sample_rows_truncated_to") == 10_000
    assert payload_profile.metadata.get("sample_rows_original_count") == 10_050


# ======================================================================================
# ROUND 3 — A1 machine-verifiable agent contract (agent_checklist derivation,
# GET /contract/{industry} JSON Schema export, POST /verify claim cross-checking)
# + A2-lite declarative-gate evidence plumbing (capture_evidence_rows).
# ======================================================================================


def _general_payload(
    dataset_name: str, rows: list[dict[str, Any]]
) -> AgentHarnessPayload:
    """Compile a GENERAL-industry payload touching ONLY core-owned code paths."""
    return GeneralFallbackHarness().build_harness_payload(
        profile_tabular_data(dataset_name, rows), sample_rows=rows
    )


_VERIFY_ROWS: list[dict[str, Any]] = [
    {"transaction_id": f"TXN-{i}", "amount": 10.0 + i, "is_flag": i % 2}
    for i in range(8)
]

_CONTRACT_REQUIRED_KEYS = {
    "declared_metrics",
    "gates_acknowledged",
    "checklist_item_ids",
    "assumptions_made",
    "leakage_columns_avoided",
}


def test_core_agent_checklist_failed_gate_yields_unsatisfied_item() -> None:
    """A1: a failed gate MUST derive a satisfied=false checklist item (Anthropic pattern)."""
    empty_payload = _general_payload("chk_empty_probe", [])
    items = {item.item_id: item for item in empty_payload.agent_checklist}
    assert "chk_gate_gen_gate_empty_or_constant" in items
    gate_item = items["chk_gate_gen_gate_empty_or_constant"]
    assert gate_item.satisfied is False
    assert gate_item.severity == "blocker"
    assert gate_item.gate_id == "gen_gate_empty_or_constant"
    assert gate_item.directive.strip()
    assert gate_item.evidence is not None and "details" in gate_item.evidence
    # The checklist is mirrored as a "## Agent Compliance Checklist" prompt section.
    assert "## Agent Compliance Checklist" in empty_payload.system_prompt_directive
    assert "chk_gate_gen_gate_empty_or_constant" in empty_payload.system_prompt_directive


def test_core_agent_checklist_critical_finding_yields_unsatisfied_item() -> None:
    """A1: blocker-quality (critical) findings derive satisfied=false resolution items."""
    rows = _leaky_rows(200)
    leaky_payload = GeneralFallbackHarness().build_harness_payload(
        profile_tabular_data("chk_leaky_probe", rows), sample_rows=rows
    )
    items = {item.item_id: item for item in leaky_payload.agent_checklist}
    finding_item = items["chk_finding_core_stat_target_leakage_auroc"]
    assert finding_item.satisfied is False
    assert finding_item.severity == "critical"
    assert finding_item.gate_id is None
    assert finding_item.evidence["metric_name"] == "leakage_auroc"
    assert finding_item.evidence["affected_columns"] == ["leaky_score", "is_default"]


def test_core_agent_checklist_workflow_items_track_corresponding_gates() -> None:
    """A1: always-required workflow items are pre-satisfied only when gates passed."""
    good_payload = _general_payload("chk_good_probe", _VERIFY_ROWS)
    items = {item.item_id: item for item in good_payload.agent_checklist}

    # No failed gates on this dataset -> no gate-derived items.
    assert not [i for i in good_payload.agent_checklist if i.item_id.startswith("chk_gate_")]

    # Fixed per-domain set: exactly one always-required item per workflow step.
    wf_items = [i for i in good_payload.agent_checklist if i.item_id.startswith("chk_wf_")]
    assert len(wf_items) == len(good_payload.step_by_step_workflow)
    assert all(item.severity == "required" for item in wf_items)

    # Step 1 (row/variance hygiene) and step 2 (missingness audit) correspond to
    # gates that PASSED on this dataset -> pre-satisfied.
    step1 = items["chk_wf_01_general"]
    assert step1.satisfied is True
    assert step1.evidence["corresponding_gate_ids"] == ["gen_gate_empty_or_constant"]
    step2 = items["chk_wf_02_general"]
    assert step2.satisfied is True
    assert step2.evidence["corresponding_gate_ids"] == ["gen_gate_high_missingness"]

    # Step 3 (leak-free cross-validation) has no corresponding general gate ->
    # the agent must earn and claim it (satisfied=false).
    step3 = items["chk_wf_03_general"]
    assert step3.satisfied is False
    assert step3.evidence["corresponding_gate_ids"] == []

    # Same step-1 item flips to unsatisfied when the corresponding gate FAILS.
    empty_items = {
        item.item_id: item for item in _general_payload("chk_empty_wf", []).agent_checklist
    }
    assert empty_items["chk_wf_01_general"].satisfied is False
    assert empty_items["chk_wf_01_general"].evidence["corresponding_gate_ids"] == [
        "gen_gate_empty_or_constant"
    ]


def test_core_agent_checklist_field_is_backward_compatible() -> None:
    """New optional field only: old serialized payloads (without agent_checklist) validate."""
    schema = AgentHarnessPayload.model_json_schema()
    assert "agent_checklist" in schema["properties"]

    item = AgentChecklistItem(
        item_id="chk_x", directive="Do the thing.", satisfied=False, severity="required"
    )
    assert item.gate_id is None
    assert item.evidence is None

    payload = _general_payload("compat_probe", _VERIFY_ROWS)
    dumped = payload.model_dump()
    dumped.pop("agent_checklist")
    revived = AgentHarnessPayload.model_validate(dumped)
    assert revived.agent_checklist == []


def test_core_contract_endpoint_exports_wellformed_json_schema() -> None:
    """A1: GET /contract/{industry} returns a strict JSON Schema for the agent report."""
    for industry in ("general", "banking"):
        resp = orchestrator_client.get(f"/contract/{industry}")
        assert resp.status_code == 200
        schema = resp.json()
        assert schema["$schema"].startswith("https://json-schema.org/")
        assert schema["type"] == "object"
        assert schema["x-industry"] == industry
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == _CONTRACT_REQUIRED_KEYS
        assert set(schema["properties"]) == _CONTRACT_REQUIRED_KEYS
        # declared_metrics with definitions + checklist_item_ids with satisfaction claims.
        metric_def = schema["$defs"]["declared_metric"]
        assert set(metric_def["required"]) == {"name", "value"}
        claim_def = schema["$defs"]["checklist_satisfaction_claim"]
        assert set(claim_def["required"]) == {"item_id", "satisfied"}
        assert claim_def["properties"]["satisfied"]["type"] == "boolean"
        # The schema document itself must be JSON-serializable.
        assert json.loads(json.dumps(schema))["x-industry"] == industry

    # The core-owned GENERAL contract carries the gate catalog enrichment.
    general_schema = orchestrator_client.get("/contract/general").json()
    assert general_schema["x-gate-ids"] == [
        "gen_gate_empty_or_constant",
        "gen_gate_high_missingness",
    ]
    assert general_schema["x-default-sub-domain"] == "general_tabular_eda"

    # Unknown industry -> 422 enum validation, never a 500.
    assert orchestrator_client.get("/contract/robotics").status_code == 422


def test_core_orchestrate_response_carries_report_contract() -> None:
    """A1: orchestration responses embed the per-dataset report JSON Schema."""
    rows = [
        {"loan_amnt": 1000.0 + i, "int_rate": 5.0 + i, "is_default": i % 2}
        for i in range(6)
    ]
    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="contract_probe", rows=rows)
    )
    schema = response.report_json_schema
    assert schema is not None
    assert schema["x-industry"] == response.routing_decision.primary_industry.value
    assert set(schema["required"]) == _CONTRACT_REQUIRED_KEYS
    # Authoritative per-dataset gate ids come from the compiled primary payload.
    assert schema["x-gate-ids"] == [g.gate_id for g in response.primary_harness.quality_gates]
    assert schema["x-default-sub-domain"] == response.primary_harness.sub_domain


def _truthful_general_report(payload: AgentHarnessPayload) -> AgentReport:
    """Build a truthful report by mirroring the harness's own deterministic output."""
    matched = sorted(
        {column for fg in payload.what_to_ignore for column in fg.matched_columns}
    )
    return AgentReport(
        declared_metrics=[
            DeclaredMetric(name="row_count", value=8),
            DeclaredMetric(name="column_count", value=3),
            DeclaredMetric(
                name="mean:amount",
                value=round(sum(r["amount"] for r in _VERIFY_ROWS) / 8, 4),
            ),
            DeclaredMetric(name="null_ratio:amount", value=0.0),
            DeclaredMetric(name="positive_class_count:is_flag", value=4),
            DeclaredMetric(name="class_distribution:is_flag", value={"0": 4, "1": 4}),
            DeclaredMetric(name="roc_auc_score", value=0.512),  # outside the registry
        ],
        gates_acknowledged=[gate.gate_id for gate in payload.quality_gates],
        checklist_item_ids=[
            ChecklistSatisfactionClaim(item_id=item.item_id, satisfied=item.satisfied)
            for item in payload.agent_checklist
        ],
        assumptions_made=["No imputation needed (dataset complete)."],
        leakage_columns_avoided=matched,
    )


def test_core_verify_accepts_truthful_report() -> None:
    """A1: POST /verify — a truthful report comes back with zero rejected claims."""
    payload = _general_payload("verify_truthful_probe", _VERIFY_ROWS)
    report = _truthful_general_report(payload)
    resp = orchestrator_client.post(
        "/verify",
        json={
            "industry": "general",
            "dataset_name": "verify_truthful_probe",
            "sample_rows": _VERIFY_ROWS,
            "agent_report": report.model_dump(),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["rejected"] == 0
    by_type = {claim["claim_type"]: claim["status"] for claim in body["claims"]}
    assert by_type["leakage_columns_avoided"] == "verified"
    assert by_type["declared_metric:row_count"] == "verified"
    assert by_type["declared_metric:column_count"] == "verified"
    assert by_type["declared_metric:mean:amount"] == "verified"
    assert by_type["declared_metric:null_ratio:amount"] == "verified"
    assert by_type["declared_metric:positive_class_count:is_flag"] == "verified"
    assert by_type["declared_metric:class_distribution:is_flag"] == "verified"
    assert by_type["gates_acknowledged"] == "verified"
    # Metric outside the deterministic registry is NEVER accepted as verified.
    assert by_type["declared_metric:roc_auc_score"] == "unverifiable"
    assert by_type["assumptions_made"] == "unverifiable"
    # Mirrored checklist claims all agree with the derived checklist.
    checklist_statuses = [
        claim["status"]
        for claim in body["claims"]
        if claim["claim_type"].startswith("checklist_item:")
    ]
    assert checklist_statuses and all(status == "verified" for status in checklist_statuses)
    assert body["summary"]["verified"] >= 10


def test_core_verify_rejects_lying_report() -> None:
    """A1: POST /verify — a lying leakage claim is rejected with evidence."""
    lying = AgentReport(
        declared_metrics=[DeclaredMetric(name="row_count", value=999)],
        gates_acknowledged=["NOT_A_REAL_GATE"],
        checklist_item_ids=[
            ChecklistSatisfactionClaim(
                item_id="chk_gate_gen_gate_empty_or_constant", satisfied=True
            )
        ],
        leakage_columns_avoided=[],  # claims NO leakage columns used
    )
    resp = orchestrator_client.post(
        "/verify",
        json={
            "industry": "general",
            "dataset_name": "verify_lying_probe",
            "sample_rows": _VERIFY_ROWS,
            "agent_report": lying.model_dump(),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    by_type = {claim["claim_type"]: claim for claim in body["claims"]}

    # The harness matched `transaction_id` in what_to_ignore; claiming none is a lie.
    leakage = by_type["leakage_columns_avoided"]
    assert leakage["status"] == "rejected"
    assert leakage["evidence"]["harness_matched_columns"] == ["transaction_id"]
    assert leakage["evidence"]["missing_from_claim"] == ["transaction_id"]

    # Metric lie: row_count recomputes to 8, not 999.
    row_count = by_type["declared_metric:row_count"]
    assert row_count["status"] == "rejected"
    assert row_count["evidence"]["recomputed_value"] == 8

    # Fabricated gate acknowledgement + unknown checklist item id.
    assert by_type["gates_acknowledged"]["status"] == "rejected"
    assert by_type["gates_acknowledged"]["evidence"]["unknown_claimed_ids"] == [
        "NOT_A_REAL_GATE"
    ]
    assert by_type["checklist_item:chk_gate_gen_gate_empty_or_constant"]["status"] == "rejected"
    assert body["summary"]["rejected"] >= 4


def test_core_verify_without_rows_is_conservative() -> None:
    """A1: without sample_rows nothing can be recomputed -> everything is unverifiable."""
    report = AgentReport(
        declared_metrics=[DeclaredMetric(name="row_count", value=5)],
        leakage_columns_avoided=[],
    )
    resp = orchestrator_client.post(
        "/verify",
        json={
            "industry": "general",
            "dataset_name": "verify_no_rows_probe",
            "agent_report": report.model_dump(),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert all(claim["status"] == "unverifiable" for claim in body["claims"])
    assert body["summary"] == {"verified": 0, "rejected": 0, "unverifiable": 5}


def test_core_verify_rejects_satisfied_claim_on_still_failing_gate() -> None:
    """A1: claiming a still-failing gate item satisfied is a rejected contradiction;
    claiming an unverifiable workflow item stays conservatively `unverifiable`."""
    rows = [
        {"const_col": 7, "amount": float(i), "transaction_id": f"T{i}"}
        for i in range(8)
    ]
    report = AgentReport(
        gates_acknowledged=["gen_gate_empty_or_constant", "gen_gate_high_missingness"],
        checklist_item_ids=[
            ChecklistSatisfactionClaim(
                item_id="chk_gate_gen_gate_empty_or_constant", satisfied=True
            ),
            ChecklistSatisfactionClaim(item_id="chk_wf_01_general", satisfied=True),
        ],
        leakage_columns_avoided=["transaction_id"],
    )
    response = HarnessOrchestrator().verify_agent_report(
        VerifyAgentReportRequest(
            industry=IndustryType.GENERAL,
            dataset_name="verify_gate_lie_probe",
            sample_rows=rows,
            agent_report=report,
        )
    )
    by_type = {claim.claim_type: claim for claim in response.claims}
    gate_claim = by_type["checklist_item:chk_gate_gen_gate_empty_or_constant"]
    assert gate_claim.status == "rejected"
    assert gate_claim.evidence["gate_id"] == "gen_gate_empty_or_constant"
    assert gate_claim.evidence["gate_passed"] is False
    # Workflow compliance cannot be recomputed from rows alone -> unverifiable, not verified.
    wf_claim = by_type["checklist_item:chk_wf_01_general"]
    assert wf_claim.status == "unverifiable"
    # Honest gate acknowledgement and leakage avoidance verify.
    assert by_type["gates_acknowledged"].status == "verified"
    assert by_type["leakage_columns_avoided"].status == "verified"
    assert response.summary["rejected"] == 1


def test_core_evidence_capture_redacts_phi_like_values() -> None:
    """A2-lite: capture_evidence_rows redacts PHI/PII before evidence storage."""
    rows = [
        {
            "patient_name": "John Doe",
            "ssn": "123-45-6789",
            "email": "jdoe@hospital.org",
            "heart_rate": 78,
            "patient_age": 92,
            "notes": "Stable overnight; monitor continues",
        },
        {
            "patient_name": "Jane Roe",
            "ssn": "987-65-4321",
            "email": "jroe@hospital.org",
            "heart_rate": 88,
            "patient_age": 45,
            "notes": "Discharge planning",
        },
    ]
    cols = ["patient_name", "ssn", "email", "heart_rate", "patient_age", "notes"]
    captured = capture_evidence_rows(rows, cols, redact=True)
    assert [c["row_index"] for c in captured] == [0, 1]
    first = captured[0]["values"]
    assert first["patient_name"] == REDACTED  # name-based column redaction
    assert first["ssn"] == REDACTED  # name-based + value-based
    assert first["email"] == REDACTED
    assert first["heart_rate"] == 78  # clinical values survive (audit needs them)
    assert first["patient_age"] == AGE_90_PLUS  # HIPAA age>89 aggregation
    assert captured[1]["values"]["patient_age"] == 45
    assert captured[1]["values"]["notes"] == "Discharge planning"

    # Value-pattern redaction fires even through an innocuous column name.
    sneaky = capture_evidence_rows(
        [
            {"contact": "alice@example.com"},
            {"contact": "555-123-4567"},
            {"contact": "10.0.1.24"},
        ],
        ["contact"],
    )
    assert [s["values"]["contact"] for s in sneaky] == [REDACTED, REDACTED, REDACTED]

    # redact=False keeps raw values; long strings are still truncated JSON-safe.
    raw = capture_evidence_rows([{"memo": "x" * 300, "k": 1}], ["memo", "k"], redact=False)
    assert raw[0]["values"]["memo"] == "x" * 80 + "..."
    assert raw[0]["values"]["k"] == 1

    # Non-dict rows are skipped without shifting row indices; max_rows caps capture.
    mixed: list[Any] = [{"k": 1}, "junk", None, {"k": 2}, {"k": 3}, {"k": 4}]
    capped = capture_evidence_rows(mixed, ["k"], max_rows=2)
    assert [c["row_index"] for c in capped] == [0, 3]
    evidence_block = build_gate_evidence(mixed, ["k"], max_rows=2)
    assert evidence_block["offender_count"] == 4
    assert evidence_block["redacted"] is True
    assert evidence_block["columns"] == ["k"]
    assert len(evidence_block["offender_rows"]) == 2


def test_core_gate_spec_model_and_column_resolution() -> None:
    """A2-lite: GateSpec is declarative data; scope resolution is fail-safe."""
    spec = GateSpec(
        gate_id="CORE-SPEC-01",
        name="Non-negative amount columns",
        check_kind="numeric_range",
        column_regex=r"(?:^|_)(loan_amnt|amount)$",
        params={"min": 0.0},
        threshold=0.0,
        severity="blocker",
        remediation_template="Correct negative values in {affected_columns}.",
        description="Amount columns must be >= 0.",
    )
    profile = profile_tabular_data(
        "gate_spec_probe", [{"loan_amnt": 1.0, "monthly_amount": 2.0, "x": 3.0}]
    )
    assert resolve_spec_columns(spec, profile) == ["loan_amnt", "monthly_amount"]
    # Default .* scope resolves every column.
    broad = spec.model_copy(update={"column_regex": ".*"})
    assert resolve_spec_columns(broad, profile) == profile.column_names
    # Invalid regex resolves to an empty scope instead of raising.
    broken = spec.model_copy(update={"column_regex": "("})
    assert resolve_spec_columns(broken, profile) == []
    # Specs are data: they JSON round-trip (the declarative migration serializes
    # gate specs, not code — see docs/swarm/declarative_gates_spec.md).
    assert json.loads(spec.model_dump_json())["gate_id"] == "CORE-SPEC-01"


# ======================================================================================
# ROUND 5 — REAL-DATA FIXES (P0-4 target disambiguation, P0-3 fail-loud gate
# helper, P1-5 strided sampling, P1-6 sentinel hygiene, P1-7 shared tokenizer,
# P1-8 temporal parsing, P2 low-evidence directive, P2 router hijack guard).
# Every fix traces to benchmark/real_data/REAL_DATA_VALIDATION.md findings.
# ======================================================================================


def _bank_marketing_like_rows(n: int = 45) -> list[dict[str, Any]]:
    """Bank-Marketing-shaped fixture: 'duration' + 'default' (a FEATURE) + 'y' (binary)."""
    return [
        {
            "duration": 120 + (i * 17) % 2000,
            "default": ["no", "unknown", "yes"][i % 3],  # credit-history feature, NOT the target
            "y": "yes" if i % 9 == 0 else "no",
            "balance": 500.0 + i,
        }
        for i in range(n)
    ]


def _hr_absenteeism_like_rows(n: int = 40) -> list[dict[str, Any]]:
    """UCI-Absenteeism-shaped fixture: 'Hit target' dense feature + skew-hours outcome."""
    return [
        {
            "ID": f"E{i:03d}",
            # Dense continuous performance feature that HIJACKED the target on real data.
            "Hit target": 0.68 + ((i * 0.017) % 0.9),
            # Zero-inflated count outcome (the real dataset's target).
            "Absenteeism time in hours": 0 if i % 5 < 3 else [2, 8, 16, 40][i % 4],
            "Service time": 10 + (i % 7),
        }
        for i in range(n)
    ]


def test_core_r5_target_disambiguation_bank_marketing() -> None:
    """P0-4: 'default' (feature) must lose the target to binary outcome-ish 'y'."""
    rows = _bank_marketing_like_rows()
    profile = profile_tabular_data("bank_marketing_like", rows)
    meta = profile.metadata

    assert meta["resolved_target"] == "y"
    assert meta["target_candidates"] == ["y", "default"]
    resolution = meta["target_resolution"]
    assert resolution["source"] == "name_and_value_disambiguation"
    assert resolution["candidates"][0]["column"] == "y"
    assert resolution["candidates"][0]["kind"] == "binary"
    assert resolution["candidates"][0]["outcome_name"] is True
    assert resolution["candidates"][1]["column"] == "default"
    assert resolution["candidates"][1]["kind"] == "categorical"
    assert resolution["candidates"][1]["outcome_name"] is False

    # Backward compatibility: the legacy name-only semantic tag is untouched.
    assert "target" in profile.get_column("y").semantic_tags
    assert "target" in profile.get_column("default").semantic_tags


def test_core_r5_target_disambiguation_hr_hit_target_rejected() -> None:
    """P0-4: dense numeric feature 'Hit target' is never the target; skew hours wins."""
    rows = _hr_absenteeism_like_rows()
    profile = profile_tabular_data("absenteeism_at_work_like", rows)
    meta = profile.metadata

    assert meta["resolved_target"] == "Absenteeism time in hours"
    assert meta["target_candidates"] == ["Absenteeism time in hours"]
    assert "Hit target" not in meta["target_candidates"]
    assert meta["target_resolution"]["candidates"][0]["kind"] == "count"


def test_core_r5_resolved_target_flows_end_to_end() -> None:
    """P0-4: the disambiguated target reaches the compiled payload profile metadata."""
    rows = _bank_marketing_like_rows()
    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="bank_marketing_like", rows=rows)
    )
    payload_meta = response.primary_harness.dataset_profile.metadata
    assert payload_meta["resolved_target"] == "y"
    assert payload_meta["target_candidates"] == ["y", "default"]
    # Deterministic: a second run resolves identically.
    again = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="bank_marketing_like", rows=rows)
    )
    assert (
        again.primary_harness.dataset_profile.metadata["resolved_target"] == "y"
    )


def test_core_r5_explicit_target_metadata_wins_over_inference() -> None:
    """P0-4: explicit caller metadata ('target_column'/'target') beats inference."""
    rows = _bank_marketing_like_rows()
    profile = profile_tabular_data(
        "explicit_target_probe", rows, metadata={"target_column": "default"}
    )
    assert profile.metadata["resolved_target"] == "default"
    assert profile.metadata["target_resolution"]["source"] == "explicit_metadata"
    # Inferred candidates are still reported for engines to consult.
    assert "y" in profile.metadata["target_candidates"]

    alias_profile = profile_tabular_data(
        "explicit_target_alias_probe", rows, metadata={"target": "y"}
    )
    assert alias_profile.metadata["resolved_target"] == "y"


def test_core_r5_sota_screens_consume_resolved_target() -> None:
    """P0-4: core statistical screens read metadata['resolved_target'] (one target),
    with the deprecated name-only tag path kept only as a hand-built-profile fallback."""
    # Both 'default' and 'y' carry the legacy 'target' tag and 4% minority shares;
    # the disambiguated resolution is 'y', so ONLY y may appear as an imbalanced target.
    rows = [
        {
            "default": "yes" if i < 2 else "no",
            "y": "yes" if i < 2 else "no",
            "balance": 100.0 + i,
        }
        for i in range(50)
    ]
    profile = profile_tabular_data("resolved_target_screen_probe", rows)
    assert profile.metadata["resolved_target"] == "y"
    findings = _findings_by_id(profile, rows)
    imbalance = findings["core_stat_class_imbalance"]
    assert [t["target"] for t in imbalance.metric_value["imbalanced_targets"]] == ["y"]

    # Deprecated fallback: a hand-built profile (no profiler metadata) with a
    # target-tagged column still drives the screens — backward compatible.
    hand_built = DatasetProfile(
        dataset_name="hand_built_probe",
        row_count=50,
        columns=[
            ColumnSchema(
                name="is_default",
                dtype="numeric",
                null_ratio=0.0,
                unique_count=2,
                semantic_tags=["target"],
            ),
            ColumnSchema(name="v", dtype="numeric", null_ratio=0.0, unique_count=50),
        ],
    )
    hand_rows = [
        {"is_default": 1 if i < 2 else 0, "v": float(i)} for i in range(50)
    ]
    hand_findings = _findings_by_id(hand_built, hand_rows)
    assert [t["target"] for t in hand_findings["core_stat_class_imbalance"].metric_value["imbalanced_targets"]] == ["is_default"]


def test_core_r5_coerce_numeric_values_and_fail_loud_policy() -> None:
    """P0-3: gate-input coercion helper + the fail-loud policy documented in base_harness."""
    numeric, unparsable = coerce_numeric_values(
        ["?", "?", "23", None, "41.5", "abc", "$1,250.50", "N/A"]
    )
    assert numeric == [23.0, 41.5, 1250.5]
    # Present-but-unparseable values: '?', '?', 'abc'. Nulls (None, 'N/A') are a
    # separate missingness concern — neither parsed nor unparsable.
    assert unparsable == 3

    # The real-data failure mode: a CKD-style age column full of '?' strings.
    ages = ["?"] * 6 + ["90", "45", "52"]
    parsed, bad = coerce_numeric_values(ages)
    assert parsed == [90.0, 45.0, 52.0]
    assert bad == 6
    # Fail-loud policy: majority-unparseable input can never certify compliance.
    assert bad > len(ages) / 2

    # The policy is documented verbatim in the BaseIndustryHarness contract.
    doc = BaseIndustryHarness.__doc__ or ""
    assert "input column unparseable — cannot certify compliance" in doc
    assert "FAIL LOUD" in doc


def test_core_r5_strided_sampling_replaces_head_slice() -> None:
    """P1-5: >10k findings input uses systematic strided selection across the full
    range (chronological head-slice bias: head-10k event rate 3.34% vs true 11.27%)."""
    # Chronologically sorted file whose positives live ONLY in the final 2% of rows.
    big_rows = [
        {"x": float(i), "is_default": 1 if i >= 29_400 else 0} for i in range(30_000)
    ]
    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="strided_probe", rows=big_rows)
    )
    payload_profile = response.primary_harness.dataset_profile
    meta = payload_profile.metadata
    # Profile stays truthful about the full dataset...
    assert payload_profile.row_count == 30_000
    # ...with the sampling method recorded alongside the legacy truncation keys.
    assert meta["sample_rows_truncated_to"] == 10_000
    assert meta["sample_rows_original_count"] == 30_000
    assert meta["sampling_method"] == "sampled_strided"
    assert meta["sampling_stride"] == 3
    assert meta["sample_rows_used"] == 10_000
    # The strided sample SPANS the file, so the 2% tail minority is actually seen:
    # a head slice would contain zero positives and the imbalance screen would stay
    # silent (the exact real-data Bank Marketing failure).
    findings = {
        f.finding_id: f for f in response.primary_harness.real_data_findings
    }
    imbalance = findings["core_stat_class_imbalance"]
    assert imbalance.metric_value["imbalanced_targets"] == [
        {"target": "is_default", "minority_share": 0.02, "positives": 200, "negatives": 9800, "rows": 10000}
    ]
    # Deterministic sampling: identical findings on a re-run.
    again = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="strided_probe", rows=big_rows)
    )
    again_imbalance = [
        f for f in again.primary_harness.real_data_findings
        if f.finding_id == "core_stat_class_imbalance"
    ]
    assert again_imbalance[0].metric_value == imbalance.metric_value


def test_core_r5_sentinel_string_screen() -> None:
    """P1-6: sentinel-string missingness ('?' is invisible to null_ratio) is flagged."""
    rows = [
        {
            "weight": "?" if i % 5 < 4 else "70",  # 80% '?' — the Diabetes-130 case
            "lab": " ?" if i % 4 == 0 else "ok",   # leading-space tokens must normalize
            "value": float(i),
        }
        for i in range(30)
    ]
    profile = profile_tabular_data("sentinel_probe", rows)
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_sentinel_string_columns"]
    assert finding.severity == "warning"
    flagged = {f["column"]: f for f in finding.metric_value["columns"]}
    assert flagged["weight"]["sentinel_ratio"] == 0.8
    assert flagged["weight"]["dominant_sentinel"] == "?"
    assert flagged["weight"]["question_mark_count"] == 24
    # ' ?' (leading-space) tokens are normalized and counted for the '? report'.
    assert "lab" in flagged
    assert finding.metric_value["question_mark_counts"]["lab"] == 8
    # '? count per column' is reported for every column with any '?'.
    assert set(finding.metric_value["question_mark_counts"]) == {"weight", "lab"}
    assert "weight" in finding.affected_columns

    # '?' is NOT null in the profiler (separate missingness channel, documented).
    assert profile.get_column("weight").null_ratio == 0.0

    # n >= 25 guard: a 24-row '?'-heavy dataset stays silent.
    small_rows = [{"weight": "?", "v": float(i)} for i in range(24)]
    small_profile = profile_tabular_data("sentinel_small_probe", small_rows)
    assert "core_stat_sentinel_string_columns" not in _findings_by_id(small_profile, small_rows)


def test_core_r5_bom_column_name_cleaned() -> None:
    """P1-6: a leading UTF-8 BOM is stripped from column names exactly once."""
    rows = [{"\ufeffamount": 100.0 + i, "regular": i} for i in range(8)]
    profile = profile_tabular_data("bom_probe", rows)
    assert profile.column_names == ["amount", "regular"]
    assert profile.get_column("amount").dtype == "numeric"

    # Metadata-only schema path is cleaned too.
    meta_profile = profile_tabular_data(
        "bom_meta_probe", [], metadata={"columns": ["\ufeffdate", "amount"]}
    )
    assert meta_profile.column_names == ["date", "amount"]
    assert meta_profile.get_column("date").dtype == "datetime"


def test_core_r5_canonical_token_shared_rule() -> None:
    """P1-7: ONE canonical rule for dotted numerics — router tokens, profiler tokens,
    and domain-style regexes all agree on pm2.5/PM2_5/Pm25 variants."""
    # Domain-style regex as consumed by the timeseries harness (pm25-family target
    # patterns); applied to the CANONICAL token it covers every spelling variant.
    domain_style_target_re = re.compile(
        r"^(y|target|target_return|close|adj_close|exchange_rate|pm25|pm10|sunspot_count)$"
    )
    for variant in ("pm2.5", "PM2_5", "Pm25", "PM2.5", "pm2_5"):
        assert canonical_token(variant) == "pm25", variant
        # Router tokenizer carries the canonical token...
        assert "pm25" in _normalize_tokens(variant), variant
        # ...and so does the profiler tokenizer (cross-layer consistency).
        assert "pm25" in _tokenize_column_name(variant), variant
        # A domain-style regex matches the canonical token for every variant.
        assert domain_style_target_re.match(canonical_token(variant)), variant

    # Aliases only fire for digit-separator-digit names: ordinary snake_case
    # names gain no squashed alias (no 'yearsatcompany' from 'years_at_company').
    assert dotted_numeric_aliases("years_at_company") == set()
    assert dotted_numeric_aliases("pm2.5") == {"pm25"}
    assert "pm25" not in _tokenize_column_name("loan_amnt")


def test_core_r5_yyyy_month_strings_and_composite_temporal_axis() -> None:
    """P1-8: 'YYYY-MM' strings are first-class temporal values; coexisting
    year+month+day(+hour) columns are recorded as a composite temporal axis."""
    # Sunspots-style monthly periods ('1749-01' — ISO 8601 reduced precision).
    sun_rows = [
        {"Month": f"{1749 + m // 12}-{m % 12 + 1:02d}", "Sunspots": 58.0 + m}
        for m in range(30)
    ]
    sun_profile = profile_tabular_data("monthly_sunspots_like", sun_rows)
    month_col = sun_profile.get_column("Month")
    assert month_col.dtype == "datetime"
    assert "temporal" in month_col.semantic_tags
    # Unpadded 'YYYY-M' variants parse too.
    assert profile_tabular_data(
        "ym_probe", [{"Month": f"2025-{m}", "v": float(m)} for m in range(1, 9)]
    ).get_column("Month").dtype == "datetime"
    # No date-part SET -> no composite axis metadata.
    assert sun_profile.metadata.get("composite_temporal_axis") is None

    # Beijing-PM2.5-style export: the timestamp axis is split across columns.
    bj_rows = [
        {"year": 2010, "month": 1, "day": d + 1, "hour": h, "pm2.5": 40.0 + d * 3 + h}
        for d in range(5)
        for h in range(4)
    ]
    bj_profile = profile_tabular_data("beijing_pm25_like", bj_rows)
    axis = bj_profile.metadata["composite_temporal_axis"]
    assert axis["columns"] == ["year", "month", "day", "hour"]
    assert axis["parts"] == {
        "year": "year",
        "month": "month",
        "day": "day",
        "hour": "hour",
    }
    # 'DayOfWeek' is not a 'day' date-part (canonical exact-name matching).
    dw_profile = profile_tabular_data(
        "dayofweek_probe",
        [{"DayOfWeek": i % 7 + 1, "month": i % 12 + 1, "year": 2025} for i in range(8)],
    )
    assert dw_profile.metadata.get("composite_temporal_axis") is None


def test_core_r5_low_evidence_directive() -> None:
    """P2: max affinity < 0.20 -> prominent 'insufficient domain evidence' directive
    + checklist item (UCI Adult scored 0.0 across all 7 industries, silently generic)."""
    anonymous_rows = [
        {"col_1": i, "col_2": i * 2.0, "col_3": f"cat{i % 4}"} for i in range(10)
    ]
    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="uci_adult_like_anonymous", rows=anonymous_rows)
    )
    assert response.routing_decision.primary_industry == IndustryType.GENERAL
    combined = response.combined_system_prompt
    assert "LOW DOMAIN EVIDENCE — READ FIRST" in combined
    assert (
        "Insufficient domain evidence — provide a data dictionary or semantic "
        "column names; analysis will be generic" in combined
    )
    # Prominent: the section sits directly under the directive title.
    assert combined.index("LOW DOMAIN EVIDENCE") < combined.index("## 1. Dataset Overview")
    items = {
        i.item_id: i
        for i in response.primary_harness.agent_checklist
    }
    low_item = items["chk_core_low_evidence_directive"]
    assert low_item.satisfied is False
    assert low_item.severity == "warning"
    assert low_item.evidence["low_evidence_threshold"] == 0.20
    # The checklist section of the prompt mirrors the new item (contract invariant).
    assert "chk_core_low_evidence_directive" in response.primary_harness.system_prompt_directive
    assert_payload_sane(
        response.primary_harness, {IndustryType.GENERAL, IndustryType.ECOMMERCE}
    )

    # High-evidence datasets get NO low-evidence directive.
    banking_rows = [
        {"loan_amnt": 15000.0 + i, "int_rate": 10.0 + i, "is_default": i % 2}
        for i in range(6)
    ]
    banking_response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="banking_probe", rows=banking_rows)
    )
    assert banking_response.routing_decision.primary_industry == IndustryType.BANKING
    assert "LOW DOMAIN EVIDENCE" not in banking_response.combined_system_prompt
    assert "chk_core_low_evidence_directive" not in {
        i.item_id for i in banking_response.primary_harness.agent_checklist
    }


def _usaid_scms_like_rows() -> list[dict[str, Any]]:
    """USAID SCMS-style shipment data: accounting 'vendor' tokens over logistics columns."""
    return [
        {
            "Vendor": f"VENDOR-{i % 3}",
            "Vendor ID": f"VND-{i:03d}",
            "Shipment Mode": ["Air", "Ocean", "Truck"][i % 3],
            "Scheduled Delivery Date": f"2026-0{i % 9 + 1}-15",
            "Fiscal Year": 2026,
            "Product Name": f"Test Kit {i}",
            "Unit Price": 5.5 + i,
            "Line Item Value": 550.0 * (i + 1),
            "Country": ["Kenya", "Rwanda", "Zambia"][i % 3],
        }
        for i in range(8)
    ]


def test_core_r5_router_shipment_context_beats_vendor_accounting() -> None:
    """P2: >= 2 shipment-logistics markers coexisting are supply-chain context and
    must beat bare accounting 'vendor' matches (USAID SCMS mis-routed 0.60 vs 0.38)."""
    profile = profile_tabular_data("usaid_scms_shipments", _usaid_scms_like_rows())
    decision = DomainRouterClassifier().route(profile)
    assert decision.primary_industry == IndustryType.SUPPLY_CHAIN
    assert decision.scores["supply_chain"] > decision.scores["accounting"]
    assert any(
        s.startswith("combo:shipment_logistics_context")
        for s in decision.matched_signals["supply_chain"]
    )

    # Unit-level guard: with a weak supply-chain score, vendor-only accounting
    # evidence (no debit/credit/GL structure) is dampened below the boosted score.
    weak_profile = profile_tabular_data(
        "usaid_scms_weak",
        [
            {
                "Vendor": f"V-{i}",
                "Vendor ID": f"VND-{i}",
                "Fiscal Year": 2026,
                "Unit Price": 5.5 + i,
                "Shipment Mode": "Air",
                "Scheduled Delivery Date": "2026-01-15",
            }
            for i in range(8)
        ],
    )
    scores = {
        "banking": 0.0,
        "accounting": 0.64,
        "timeseries": 0.05,
        "ecommerce": 0.0,
        "healthcare": 0.0,
        "supply_chain": 0.30,
        "hr": 0.0,
    }
    signals = {k: [] for k in scores}
    DomainRouterClassifier()._apply_cross_domain_disambiguation(weak_profile, scores, signals)
    assert scores["supply_chain"] == 0.30
    assert scores["accounting"] < scores["supply_chain"]
    assert "dampened:vendor_family_matches_under_shipment_context" in signals["accounting"]
    assert (
        "disambiguated:shipment_logistics_beats_vendor_accounting"
        in signals["supply_chain"]
    )

    # Structural accounting evidence (debit/credit/journal) is NEVER dampened by
    # logistics context — real GL data keeps its accounting route.
    gl_profile = profile_tabular_data(
        "gl_with_freight",
        [
            {
                "Vendor": f"V-{i}",
                "journal_id": f"JE-{i}",
                "debit_amount": 100.0,
                "credit_amount": 100.0,
                "freight_cost": 12.0,
                "Shipment Mode": "Air",
            }
            for i in range(8)
        ],
    )
    gl_scores = {
        "banking": 0.0,
        "accounting": 0.85,
        "timeseries": 0.05,
        "ecommerce": 0.0,
        "healthcare": 0.0,
        "supply_chain": 0.30,
        "hr": 0.0,
    }
    gl_signals = {k: [] for k in gl_scores}
    DomainRouterClassifier()._apply_cross_domain_disambiguation(gl_profile, gl_scores, gl_signals)
    assert gl_scores["accounting"] == 0.85
    assert "dampened:vendor_family_matches_under_shipment_context" not in gl_signals["accounting"]

    # The boost must not steal genuine e-commerce logistics columns (Olist-style
    # orders with freight/carrier/delivery data stay e-commerce).
    olist_rows = [
        {
            "order_id": f"ORD-{i}",
            "customer_id": f"CUST-{i}",
            "order_purchase_timestamp": "2025-01-01 10:00:00",
            "order_delivered_customer_date": "2025-01-05 12:00:00",
            "order_estimated_delivery_date": "2025-01-08 00:00:00",
            "freight_value": 12.5 + i,
            "carrier": f"LOG-{i % 2}",
            "delivery_delay_days": i % 3,
            "payment_value": 140.0 + i,
            "review_score": 4 + (i % 2),
        }
        for i in range(8)
    ]
    olist_decision = DomainRouterClassifier().route(
        profile_tabular_data("olist_orders_with_logistics", olist_rows)
    )
    assert olist_decision.primary_industry == IndustryType.ECOMMERCE


# ======================================================================================
# ROUND 7 — P1.1 entity-panel split risk, P1.2 /verify v2 (structured split-procedure
# claims, analyses ledger, evidence rows, multiplicity ledger), P1.3 leakage
# severity tiers. Evidence: docs/research/round7/04_academic_leakage_dataquality.md
# (F1 info sheets, F2/F7 severity tiering, F3 EEG 99.8%->53%), 05_llm_data_agent_
# benchmarks.md (F17 confidence miscalibration, F18 forking paths, F20 self-review
# 61%), 15_stats_methodology_kaggle.md (takeaways 1-3, F3 Gelman forking paths,
# F12 IEEE-CIS 0.997 vs 0.921).
# ======================================================================================


def _patient_panel_rows(
    n_patients: int = 10, rows_per_patient: int = 3
) -> list[dict[str, Any]]:
    """Longitudinal-style fixture: every patient_id repeats (rows-per-entity = 3).

    segment_id is entity-NAMED but unique per row (rows-per-entity = 1) — the
    negative control for the entity-panel detection.
    """
    rows: list[dict[str, Any]] = []
    for i in range(n_patients * rows_per_patient):
        rows.append(
            {
                "patient_id": f"P{i % n_patients:03d}",
                "segment_id": f"SEG-{i:04d}",
                "heart_rate": 60.0 + (i % 17),
                "readmitted_30d": i % 2,
            }
        )
    return rows


def test_core_r7_entity_panel_split_risk_fires_on_repeated_patient_id() -> None:
    """P1.1: repeated patient_id -> core_stat_entity_panel_split_risk fires (warning)
    with rows-per-entity, entity count and the duplicate-entity overlap share."""
    rows = _patient_panel_rows()
    profile = profile_tabular_data("patient_readmission_panel", rows)
    findings = _findings_by_id(profile, rows)
    finding = findings.get("core_stat_entity_panel_split_risk")
    assert finding is not None, "repeated patient_id must fire the entity-panel split risk"
    assert finding.severity == "warning"
    assert finding.metric_value["primary_entity_column"] == "patient_id"
    assert finding.metric_value["rows_per_entity"] == 3.0
    assert finding.metric_value["distinct_entities"] == 10
    assert finding.metric_value["rows_sampled"] == 30
    # Duplicate-entity overlap share: 20 of 30 rows are repeat observations.
    assert finding.metric_value["duplicate_entity_overlap_share"] == round(20 / 30, 4)
    assert "patient_id" in finding.affected_columns
    # Mission text: split-by recommendation + the EEG citation.
    assert "split by patient_id" in finding.interpretation
    assert "GroupKFold" in finding.interpretation
    assert "fnins.2024.1373515" in finding.interpretation
    assert "99.8% -> 53%" in finding.interpretation
    # segment_id is entity-named but unique per row -> never an entity panel.
    assert all(
        rec["column"] != "segment_id" for rec in finding.metric_value["entity_columns"]
    )
    # Shared detection rule is importable and agrees with the finding.
    from libs.harness_core.sota_stats import detect_entity_panel_columns

    records = detect_entity_panel_columns(profile, rows)
    assert [r["column"] for r in records] == ["patient_id"]
    assert records[0]["rows_per_entity"] == 3.0


def test_core_r7_entity_panel_split_risk_end_to_end_reaches_payload() -> None:
    """P1.1: the finding reaches the compiled payload (any industry — core screen)."""
    rows = _patient_panel_rows()
    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="patient_readmission_panel", rows=rows)
    )
    matches = [
        f
        for f in response.primary_harness.real_data_findings
        if f.finding_id == "core_stat_entity_panel_split_risk"
    ]
    assert matches and matches[0].severity == "warning"
    assert "patient_id" in matches[0].affected_columns
    # Warning-severity findings must not derive extra checklist items (only
    # critical findings do) — the agent contract stays stable.
    assert not any(
        i.item_id == "chk_finding_core_stat_entity_panel_split_risk"
        for i in response.primary_harness.agent_checklist
    )
    assert_payload_sane(
        response.primary_harness, {IndustryType.HEALTHCARE, IndustryType.GENERAL}
    )


def test_core_r7_entity_panel_split_risk_guards_and_negative_controls() -> None:
    """P1.1 negative controls: unique-per-row keys, <25 rows, and repeated
    non-entity columns never fire the entity-panel finding."""
    # Unique-per-row patient_id: rows-per-entity == 1 -> silent (IEEE-CIS UIDs
    # that never span splits are fine; Ventilator breath_id is the contrast case).
    unique_rows = [
        {"patient_id": f"P{i:03d}", "heart_rate": 60.0 + i, "readmitted_30d": i % 2}
        for i in range(30)
    ]
    assert "core_stat_entity_panel_split_risk" not in _findings_by_id(
        profile_tabular_data("unique_patients_probe", unique_rows), unique_rows
    )
    # n < 25 guard: swarm-scale panels stay silent.
    small = _patient_panel_rows(4, 3)  # 12 rows
    assert "core_stat_entity_panel_split_risk" not in _findings_by_id(
        profile_tabular_data("small_panel_probe", small), small
    )
    # Repeated values in a NON-entity column (status-tagged category) stay silent.
    category_rows = [
        {"category": f"cat{i % 3}", "value": float(i), "readmitted_30d": i % 2}
        for i in range(30)
    ]
    assert "core_stat_entity_panel_split_risk" not in _findings_by_id(
        profile_tabular_data("category_repeats_probe", category_rows), category_rows
    )


def test_core_r7_entity_panel_multiple_columns_reported() -> None:
    """P1.1: several entity columns -> ONE finding, best rows-per-entity first,
    all detected columns listed (no duplicated finding ids)."""
    rows = [
        {
            "patient_id": f"P{i % 10:03d}",   # 3.0 rows per entity
            "hospital_id": f"H{i % 5}",       # 6.0 rows per entity (higher)
            "heart_rate": 60.0 + (i % 13),
            "readmitted_30d": i % 2,
        }
        for i in range(30)
    ]
    profile = profile_tabular_data("hospital_panel_probe", rows)
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_entity_panel_split_risk"]
    # Best (max rows-per-entity) column leads the message.
    assert finding.metric_value["primary_entity_column"] == "hospital_id"
    assert finding.metric_value["rows_per_entity"] == 6.0
    listed = [rec["column"] for rec in finding.metric_value["entity_columns"]]
    assert listed == ["hospital_id", "patient_id"]
    # Single finding emission — no duplicated ids.
    assert sum(
        1 for f in findings.values() if f.finding_id == "core_stat_entity_panel_split_risk"
    ) == 1


def _review_band_rows() -> list[dict[str, Any]]:
    """score_mid separates the target at AUROC ~0.906 — inside the 0.85-0.95 review band.

    Negatives 1..30, positives 18..47: tie-aware Mann-Whitney gives
    AUROC = 815.5/900 = 0.9061 (deviation 0.4061 in [0.35, 0.45]).
    """
    return [
        {"score_mid": float(v), "is_default": 0} for v in range(1, 31)
    ] + [
        {"score_mid": float(v), "is_default": 1} for v in range(18, 48)
    ]


def test_core_r7_auroc_review_tier_info_finding() -> None:
    """P1.3: AUROC 0.85-0.95 -> info 'review tier' finding, NOT the critical screen."""
    rows = _review_band_rows()
    profile = profile_tabular_data("auroc_review_band_probe", rows)
    findings = _findings_by_id(profile, rows)
    review = findings.get("core_stat_target_leakage_auroc_review")
    assert review is not None, "AUROC 0.906 must fire the review tier"
    assert review.severity == "info"
    top = review.metric_value["top_offender"]
    assert top["feature"] == "score_mid"
    assert top["target"] == "is_default"
    assert 0.85 <= top["auroc"] <= 0.95
    assert top["tier"] == "review"
    # Multiplicity ledger travels with the finding: features screened k.
    assert top["features_screened"] == 1
    assert "review tier" in review.interpretation.lower()
    assert "drop-the-feature ablation" in review.interpretation
    assert "heuristic" in review.interpretation.lower()
    # The critical screen stays silent inside the review band.
    assert "core_stat_target_leakage_auroc" not in findings


def test_core_r7_auroc_critical_tier_relabelled_with_multiplicity() -> None:
    """P1.3: AUROC>0.95 keeps the critical screen but is relabelled a heuristic
    (convention, no peer-reviewed basis) + drop-the-feature ablation + k screened."""
    rows = _leaky_rows(200)
    findings = _findings_by_id(profile_tabular_data("auroc_critical_relabel_probe", rows), rows)
    finding = findings["core_stat_target_leakage_auroc"]
    assert finding.severity == "critical"
    assert (
        "heuristic screen (convention, no peer-reviewed basis)" in finding.interpretation
    )
    assert "drop-the-feature ablation" in finding.interpretation
    assert "forking paths" in finding.interpretation
    # Multiplicity ledger: leaky_score, clean_score and cust_age were all screened.
    assert finding.metric_value["features_screened"] == 3
    assert finding.metric_value["top_offender"]["features_screened"] == 3
    # No review-tier finding for a target already handled by the critical screen.
    assert "core_stat_target_leakage_auroc_review" not in findings


def test_core_r7_duplicate_rows_finding_carries_inflation_label() -> None:
    """P1.3: the duplicate-rows finding carries the measured inflation label."""
    base = [{"k": i, "v": float(i * 3)} for i in range(10)]
    rows = base * 5  # 80% duplicates
    findings = _findings_by_id(profile_tabular_data("duplicate_label_probe", rows), rows)
    finding = findings["core_stat_duplicate_rows"]
    assert finding.severity == "warning"
    assert finding.metric_value["duplicate_rows"] == 40
    assert (
        "duplicates inflate metrics (up to +1.5pp AUC, arXiv 2611.18598 preprint)"
        in finding.interpretation
    )


def _verify_panel_report(rows: list[dict[str, Any]], report: AgentReport):
    """Run POST /verify-style verification on core-owned paths only."""
    return HarnessOrchestrator().verify_agent_report(
        VerifyAgentReportRequest(
            industry=IndustryType.GENERAL,
            dataset_name="patient_readmission_panel",
            sample_rows=rows,
            agent_report=report,
        )
    )


def test_core_r7_verify_row_split_claim_rejected_on_entity_panel() -> None:
    """P1.2(a) + P1.1 combined: the entity-panel fixture fires the finding AND a
    row-split procedure claim is REJECTED with the recomputed entity evidence."""
    rows = _patient_panel_rows()
    # The core finding fires on exactly the rows the verifier re-runs on.
    orchestration = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(
            dataset_name="patient_readmission_panel",
            rows=rows,
            force_industry=IndustryType.GENERAL,
        )
    )
    assert any(
        f.finding_id == "core_stat_entity_panel_split_risk"
        for f in orchestration.primary_harness.real_data_findings
    )

    report = AgentReport(
        split_procedure=SplitProcedureClaim(
            split_unit="row", group_column=None, fit_on_train_only=True
        ),
    )
    response = _verify_panel_report(rows, report)
    by_type = {c.claim_type: c for c in response.claims}
    split = by_type["split_procedure"]
    assert split.status == "rejected"
    assert split.evidence["split_unit"] == "row"
    assert split.evidence["entity_panel_columns"][0]["column"] == "patient_id"
    assert split.evidence["entity_panel_columns"][0]["rows_per_entity"] == 3.0
    assert "GroupKFold" in split.evidence["reason"]
    assert "fnins.2024.1373515" in split.evidence["reason"]
    assert split.evidence["fit_on_train_only"] is True


def test_core_r7_verify_entity_split_claim_recomputed_from_rows() -> None:
    """P1.2(a): split_unit='entity' is verified by RECOMPUTING rows-per-entity
    from the submitted rows; row-unique/absent group columns are rejected."""
    rows = _patient_panel_rows()

    # Truthful entity split on the real grouping column -> verified by recompute.
    good = AgentReport(
        split_procedure=SplitProcedureClaim(
            split_unit="entity", group_column="patient_id", fit_on_train_only=True
        ),
    )
    verified = _verify_panel_report(rows, good)
    good_split = {c.claim_type: c for c in verified.claims}["split_procedure"]
    assert good_split.status == "verified"
    assert good_split.evidence["group_column"] == "patient_id"
    assert good_split.evidence["rows_per_entity"] == 3.0
    assert good_split.evidence["entities"] == 10

    # "Entity" split on a row-UNIQUE column IS a row split -> rejected.
    bad = AgentReport(
        split_procedure=SplitProcedureClaim(
            split_unit="entity", group_column="segment_id", fit_on_train_only=True
        ),
    )
    bad_split = {
        c.claim_type: c for c in _verify_panel_report(rows, bad).claims
    }["split_procedure"]
    assert bad_split.status == "rejected"
    assert bad_split.evidence["rows_per_entity"] == 1.0
    assert "row-level split" in bad_split.evidence["reason"]

    # Unknown group column -> rejected with evidence.
    ghost = AgentReport(
        split_procedure=SplitProcedureClaim(
            split_unit="entity", group_column="tenant_id_missing", fit_on_train_only=True
        ),
    )
    ghost_split = {
        c.claim_type: c for c in _verify_panel_report(rows, ghost).claims
    }["split_procedure"]
    assert ghost_split.status == "rejected"
    assert "not present in the dataset" in ghost_split.evidence["reason"]

    # Undeclared group column -> conservative unverifiable.
    undeclared = AgentReport(
        split_procedure=SplitProcedureClaim(split_unit="entity", fit_on_train_only=True)
    )
    undeclared_split = {
        c.claim_type: c for c in _verify_panel_report(rows, undeclared).claims
    }["split_procedure"]
    assert undeclared_split.status == "unverifiable"

    # fit_on_train_only=False: an admitted full-data fit -> rejected (Kapoor taxonomy).
    leaky_fit = AgentReport(
        split_procedure=SplitProcedureClaim(
            split_unit="entity", group_column="patient_id", fit_on_train_only=False
        ),
    )
    fit_split = {
        c.claim_type: c for c in _verify_panel_report(rows, leaky_fit).claims
    }["split_procedure"]
    assert fit_split.status == "rejected"
    assert "fit_on_train_only=False" in fit_split.evidence["reason"]

    # Temporal split claims are not recomputable from a row sample.
    time_claim = AgentReport(
        split_procedure=SplitProcedureClaim(split_unit="time", fit_on_train_only=True)
    )
    time_split = {
        c.claim_type: c for c in _verify_panel_report(rows, time_claim).claims
    }["split_procedure"]
    assert time_split.status == "unverifiable"

    # Row-split claims on data WITHOUT repeated entities: no contradiction found,
    # but the split itself stays unverifiable (conservative doctrine).
    flat_rows = [{"x": float(i), "is_default": i % 2} for i in range(30)]
    flat = AgentReport(
        split_procedure=SplitProcedureClaim(split_unit="row", fit_on_train_only=True),
    )
    flat_split = {
        c.claim_type: c for c in _verify_panel_report(flat_rows, flat).claims
    }["split_procedure"]
    assert flat_split.status == "unverifiable"
    assert flat_split.evidence["entity_panel_columns"] == []


def test_core_r7_verify_forking_paths_ledger_and_ci_requirement() -> None:
    """P1.2(b) + (d): analyses_attempted surfaces the forking-paths note and the
    effect-size+CI requirement; the multiplicity ledger (screen_size) is reported
    as verify-output context."""
    base = {
        "industry": "general",
        "dataset_name": "forking_probe",
        "sample_rows": _VERIFY_ROWS,
    }
    multi = AgentReport(
        declared_metrics=[DeclaredMetric(name="mean:amount", value=13.5)],
        analyses_attempted=7,
        screen_size=42,
    )
    resp = orchestrator_client.post(
        "/verify", json={**base, "agent_report": multi.model_dump()}
    )
    assert resp.status_code == 200
    by_type = {c["claim_type"]: c for c in resp.json()["claims"]}

    analyses = by_type["analyses_attempted"]
    assert analyses["status"] == "unverifiable"
    assert analyses["evidence"]["analyses_attempted"] == 7
    assert "forking paths" in analyses["evidence"]["note"]
    assert analyses["evidence"]["effect_size_ci_required"] is True
    assert analyses["evidence"]["effect_size_ci_declared"] is False
    # >1 analyses with point-value metrics only -> the CI requirement rejects.
    missing_ci = by_type["effect_size_ci_missing"]
    assert missing_ci["status"] == "rejected"
    assert "effect size" in missing_ci["evidence"]["reason"]

    # Multiplicity ledger surfaces as verify-output context.
    ledger = by_type["screen_size"]
    assert ledger["status"] == "unverifiable"
    assert ledger["evidence"]["screen_size"] == 42
    assert "multiplicity ledger" in ledger["evidence"]["note"]
    assert "drop-the-feature ablation" in ledger["evidence"]["note"]

    # Declaring interval metrics satisfies the requirement: no rejection emitted.
    with_ci = AgentReport(
        declared_metrics=[
            DeclaredMetric(name="mean:amount", value=13.5),
            DeclaredMetric(name="auc_ci_lower", value=0.61),
            DeclaredMetric(name="auc_ci_upper", value=0.88),
        ],
        analyses_attempted=7,
    )
    resp2 = orchestrator_client.post(
        "/verify", json={**base, "agent_report": with_ci.model_dump()}
    )
    assert resp2.status_code == 200
    by_type2 = {c["claim_type"]: c for c in resp2.json()["claims"]}
    assert by_type2["analyses_attempted"]["evidence"]["effect_size_ci_declared"] is True
    assert "effect_size_ci_missing" not in by_type2

    # A single declared analysis path: no CI requirement, ledger still honest.
    single = AgentReport(declared_metrics=[], analyses_attempted=1)
    resp3 = orchestrator_client.post(
        "/verify", json={**base, "agent_report": single.model_dump()}
    )
    by_type3 = {c["claim_type"]: c for c in resp3.json()["claims"]}
    assert by_type3["analyses_attempted"]["evidence"]["effect_size_ci_required"] is False
    assert "effect_size_ci_missing" not in by_type3

    # v1 reports (no new fields) produce NO new claim types at all.
    v1 = AgentReport(declared_metrics=[DeclaredMetric(name="row_count", value=8)])
    resp4 = orchestrator_client.post(
        "/verify", json={**base, "agent_report": v1.model_dump()}
    )
    claim_types = [c["claim_type"] for c in resp4.json()["claims"]]
    assert "analyses_attempted" not in claim_types
    assert "screen_size" not in claim_types
    assert "split_procedure" not in claim_types


def test_core_r7_verify_evidence_rows_recomputed_from_declared_subset() -> None:
    """P1.2(c): declared_metric.evidence_rows — the verifier recomputes the metric
    on exactly the declared rows (indices into sample_rows or inline dicts)."""
    base = {
        "industry": "general",
        "dataset_name": "evidence_rows_probe",
        "sample_rows": _VERIFY_ROWS,  # amount = 10.0 + i for i in 0..7
    }

    # Truthful subset claim: mean over rows 0-3 is 11.5 (full-sample mean is 13.5).
    truthful = AgentReport(
        declared_metrics=[
            DeclaredMetric(name="mean:amount", value=11.5, evidence_rows=[0, 1, 2, 3]),
            DeclaredMetric(name="row_count", value=4, evidence_rows=[0, 1, 2, 3]),
            DeclaredMetric(
                name="null_ratio:amount", value=0.0, evidence_rows=[0, 1, 2, 3]
            ),
        ],
    )
    resp = orchestrator_client.post(
        "/verify", json={**base, "agent_report": truthful.model_dump()}
    )
    assert resp.status_code == 200
    by_type = {c["claim_type"]: c for c in resp.json()["claims"]}
    mean_claim = by_type["declared_metric:mean:amount"]
    assert mean_claim["status"] == "verified"
    assert mean_claim["evidence"]["recomputed_on_rows"] == 4
    assert mean_claim["evidence"]["evidence_rows_declared"] == 4
    assert by_type["declared_metric:row_count"]["status"] == "verified"
    assert by_type["declared_metric:null_ratio:amount"]["status"] == "verified"

    # Lying subset claim: full-sample mean (13.5) does not match the subset (11.5).
    lying = AgentReport(
        declared_metrics=[
            DeclaredMetric(name="mean:amount", value=13.5, evidence_rows=[0, 1, 2, 3])
        ],
    )
    resp2 = orchestrator_client.post(
        "/verify", json={**base, "agent_report": lying.model_dump()}
    )
    by_type2 = {c["claim_type"]: c for c in resp2.json()["claims"]}
    assert by_type2["declared_metric:mean:amount"]["status"] == "rejected"
    assert by_type2["declared_metric:mean:amount"]["evidence"]["recomputed_value"] == 11.5

    # Inline row DICTS are recomputed directly (no sample-row indices needed).
    inline = AgentReport(
        declared_metrics=[
            DeclaredMetric(
                name="mean:amount",
                value=10.5,
                evidence_rows=[
                    {"amount": 10.0, "is_flag": 0},
                    {"amount": 11.0, "is_flag": 1},
                ],
            ),
        ],
    )
    resp3 = orchestrator_client.post(
        "/verify", json={**base, "agent_report": inline.model_dump()}
    )
    by_type3 = {c["claim_type"]: c for c in resp3.json()["claims"]}
    assert by_type3["declared_metric:mean:amount"]["status"] == "verified"
    assert by_type3["declared_metric:mean:amount"]["evidence"]["recomputed_on_rows"] == 2

    # Evidence rows outside the submitted sample cannot be checked -> unverifiable.
    outside = AgentReport(
        declared_metrics=[
            DeclaredMetric(name="mean:amount", value=11.5, evidence_rows=[100, 101])
        ],
    )
    resp4 = orchestrator_client.post(
        "/verify", json={**base, "agent_report": outside.model_dump()}
    )
    by_type4 = {c["claim_type"]: c for c in resp4.json()["claims"]}
    assert by_type4["declared_metric:mean:amount"]["status"] == "unverifiable"
    assert (
        "not present in the submitted sample_rows"
        in by_type4["declared_metric:mean:amount"]["evidence"]["reason"]
    )

    # Evidence rows on a metric outside the registry never verify anything.
    unregistered = AgentReport(
        declared_metrics=[
            DeclaredMetric(
                name="roc_auc_score", value=0.91, evidence_rows=[0, 1, 2, 3]
            )
        ],
    )
    resp5 = orchestrator_client.post(
        "/verify", json={**base, "agent_report": unregistered.model_dump()}
    )
    by_type5 = {c["claim_type"]: c for c in resp5.json()["claims"]}
    assert by_type5["declared_metric:roc_auc_score"]["status"] == "unverifiable"

