"""Per-industry JSON Schema contract for the downstream agent's final report (A1.2).

Implements recommendation R1 of docs/swarm/research/agent_harness_best_practices.md:
the harness payload was structured but the *agent's answer* had no schema contract.
OpenAI-class structured outputs make schema adherence enforceable end-to-end, and
the orchestrator's ``POST /verify`` endpoint cross-checks report claims against a
deterministic harness re-run. The schema is strict (all properties listed in
``required``; ``additionalProperties: false``) so it can be passed directly as a
strict structured-output format.
"""

from __future__ import annotations

from typing import Any

from libs.harness_core.models import IndustryType

CONTRACT_SCHEMA_VERSION = "1.0.0"
CONTRACT_JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"

#: Deterministic metric names POST /verify can recompute from sample_rows. Anything
#: else in declared_metrics is conservatively marked "unverifiable", never verified.
VERIFIABLE_METRIC_NAMES: tuple[str, ...] = (
    "row_count",
    "column_count",
    "mean:<column>",
    "null_ratio:<column>",
    "positive_class_count:<column>",
    "class_distribution:<column>",
)

_INDUSTRY_CONTRACT_NOTES: dict[str, str] = {
    IndustryType.BANKING.value: (
        "Banking/credit contract: post-default recovery/collection columns and high-cardinality "
        "entity identifiers flagged by the harness MUST appear in leakage_columns_avoided; "
        "entity-grouped (GroupKFold/OOT) split discipline must be claimed in checklist_item_ids."
    ),
    IndustryType.ACCOUNTING.value: (
        "Accounting/audit contract: bookkeeping-identity violations (unbalanced debit/credit) and "
        "impossible-value columns must be acknowledged; ledger surrogate keys are never model features."
    ),
    IndustryType.TIMESERIES.value: (
        "Forecasting contract: temporal leakage (future covariates, in-sample scaling across time) "
        "must be explicitly claimed against the leakage_columns_avoided and checklist items."
    ),
    IndustryType.ECOMMERCE.value: (
        "E-commerce/experimentation contract: post-outcome columns (refund/chargeback flags) and "
        "session/order surrogate IDs flagged by the harness MUST appear in leakage_columns_avoided."
    ),
    IndustryType.HEALTHCARE.value: (
        "Healthcare contract (PHI): every HIPAA Safe Harbor identifier column the harness "
        "quarantines MUST appear in leakage_columns_avoided; never echo PHI values in declared_metrics."
    ),
    IndustryType.SUPPLY_CHAIN.value: (
        "Supply-chain contract: impossible physical values and entity grouping violations flagged by "
        "the harness must be acknowledged via checklist_item_ids before results are reported."
    ),
    IndustryType.HR.value: (
        "People-analytics contract: post-outcome attrition columns and employee surrogate IDs "
        "flagged by the harness MUST appear in leakage_columns_avoided."
    ),
    IndustryType.GENERAL.value: (
        "General tabular contract: high-cardinality surrogate identifiers quarantined by the harness "
        "MUST appear in leakage_columns_avoided; split discipline must be claimed in checklist_item_ids."
    ),
}


def build_agent_report_contract(
    industry: IndustryType,
    gate_ids: list[str] | None = None,
    sub_domain: str | None = None,
) -> dict[str, Any]:
    """Build the JSON Schema contract for a downstream agent's final report.

    ``gate_ids``/``sub_domain`` enrich the contract with the authoritative gate
    catalog when known (per-dataset from an orchestration response, or the domain's
    default sub-domain from ``GET /contract/{industry}``). The schema itself is
    industry-parameterized; the five required report fields are identical across
    industries so clients can validate uniformly.
    """
    industry_note = _INDUSTRY_CONTRACT_NOTES.get(
        industry.value, _INDUSTRY_CONTRACT_NOTES[IndustryType.GENERAL.value]
    )
    contract: dict[str, Any] = {
        "$schema": CONTRACT_JSON_SCHEMA_DRAFT,
        "$id": f"urn:agent-harness:agent-report-contract:{industry.value}:v{CONTRACT_SCHEMA_VERSION}",
        "title": f"Agent Final Analysis Report Contract — {industry.value}",
        "type": "object",
        "description": (
            f"Strict output contract for the downstream AI analysis agent working a {industry.value} "
            "dataset. Every field is required. The orchestrator's POST /verify endpoint re-runs the "
            "deterministic harness on the submitted sample_rows and cross-checks each claim; claims "
            "that cannot be verified deterministically are reported as 'unverifiable' and are never "
            "accepted as verified. " + industry_note
        ),
        "x-industry": industry.value,
        "x-contract-version": CONTRACT_SCHEMA_VERSION,
        "x-verification-endpoint": "/verify",
        "x-verifiable-metrics": list(VERIFIABLE_METRIC_NAMES),
        "x-execution-evidence": {
            "request_property": "execution_evidence",
            "claim_type": "training_execution",
            "description": (
                "Supply a saved split_manifest and, optionally, fitted_imputation "
                "alongside the report. Include the complete, ordered source rows "
                "as sample_rows. The verifier reproduces the partition and can "
                "refit imputation using its training rows. Use verify_imputation "
                "to require the fit artifact when it is missing."
            ),
        },
        "additionalProperties": False,
        "required": [
            "declared_metrics",
            "gates_acknowledged",
            "checklist_item_ids",
            "assumptions_made",
            "leakage_columns_avoided",
        ],
        "properties": {
            "declared_metrics": {
                "type": "array",
                "description": (
                    "Every quantitative claim in the final report. Names matching the "
                    "x-verifiable-metrics patterns are recomputed by POST /verify from sample_rows "
                    "(row_count, column_count, mean:<col>, null_ratio:<col>, "
                    "positive_class_count:<col>, class_distribution:<col>); other metrics are "
                    "recorded but unverifiable."
                ),
                "items": {"$ref": "#/$defs/declared_metric"},
            },
            "gates_acknowledged": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "gate_id list for every gate in the compiled harness payload's quality_gates "
                    "that the agent reviewed. Every FAILED gate_id MUST be included; unknown ids "
                    "and omitted failed gates are rejected by POST /verify."
                ),
            },
            "checklist_item_ids": {
                "type": "array",
                "description": (
                    "Satisfaction claims for the payload's agent_checklist items — one "
                    "{item_id, satisfied} claim per checklist item. Contradicting a deterministic "
                    "harness result (e.g. claiming a still-failing gate item satisfied) is rejected."
                ),
                "items": {"$ref": "#/$defs/checklist_satisfaction_claim"},
            },
            "assumptions_made": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Explicit analytical assumptions (imputations, exclusions, unit conversions). "
                    "Recorded for audit; not machine-verifiable."
                ),
            },
            "leakage_columns_avoided": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Columns excluded from modeling because the harness listed them in "
                    "what_to_ignore (leakage / quarantine / surrogate IDs). Cross-checked against "
                    "the harness's matched what_to_ignore columns — claiming none while the harness "
                    "matched any is rejected."
                ),
            },
        },
        "$defs": {
            "declared_metric": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "value"],
                "properties": {
                    "name": {
                        "type": "string",
                        "description": (
                            "Metric identifier, e.g. 'row_count', 'mean:loan_amnt', "
                            "'positive_class_count:is_default'."
                        ),
                    },
                    "value": {
                        "description": "The reported metric value (numeric, categorical, or distribution dict)."
                    },
                    "computation": {
                        "type": "string",
                        "description": "How the metric was computed (formula / window / filter).",
                    },
                },
            },
            "checklist_satisfaction_claim": {
                "type": "object",
                "additionalProperties": False,
                "required": ["item_id", "satisfied"],
                "properties": {
                    "item_id": {
                        "type": "string",
                        "description": "item_id from the payload's agent_checklist.",
                    },
                    "satisfied": {
                        "type": "boolean",
                        "description": "The agent's claim that this checklist item is satisfied.",
                    },
                },
            },
        },
    }
    if gate_ids:
        contract["x-gate-ids"] = list(gate_ids)
    if sub_domain:
        contract["x-default-sub-domain"] = sub_domain
    return contract
