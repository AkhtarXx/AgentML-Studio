"""studio/mcp_server.py — stdio MCP server + the shared studio tool layer.

Wire protocol (studio/CONTRACTS.md, "mcp_server.py + cli.py"): newline-delimited
JSON-RPC 2.0 over stdin/stdout — one JSON message per line, every response
written and flushed immediately. stdout is protocol-only; diagnostics go to
stderr.

Methods
-------
    initialize                 -> {protocolVersion (echoed), capabilities, serverInfo}
    notifications/initialized  -> accepted silently (no response, like all notifications)
    ping                       -> {} (protocol-level liveness ping)
    tools/list                 -> {tools: [{name, description, inputSchema}, ...]}
    tools/call                 -> {content: [{type: "text", text: "<json result>"}]}

Error handling (the loop NEVER crashes on a bad message):

* unparsable line / non-object message  -> JSON-RPC error -32700 (parse error)
* unknown method (on a request)        -> -32601 (method not found)
* invalid tools/call arguments          -> -32602 (invalid params)
* anything a tool raises at run time    -> -32603 (internal error, message kept)

stdin EOF exits cleanly (exit code 0).

Tools
-----
The tools are implemented exactly once in :class:`StudioTools` — the JSON-RPC
layer here and the argparse front-end in ``studio/cli.py`` share the same
instances (one implementation, two transports). ``verify_report`` does NOT
reimplement claim checking: it builds the request and calls
``HarnessOrchestrator.verify_agent_report`` — the exact internal function the
FastAPI ``POST /verify`` endpoint (services/orchestrator_service/app.py) calls —
on the dataset's stored rows and its routed industry.

Answer receipts (Wave 1, panel #1 consensus): every DATASET-SCOPED tool
response carries one provenance envelope (``studio/receipts.py``)::

    {"receipt": {tool, dataset, version, content_hash, engine_fingerprint,
                 gate_summary, ran_at}, ...result}

ONE envelope per response (first key, so truncation can never cut it); list
results (``get_lineage``, ``suggest_actions``) arrive wrapped as
``{"receipt": ..., "items": [...]}``. The lake-wide inventory/liveness tools
(``ping``, ``list_datasets``, ``list_actions``) carry no envelope — one
envelope describes ONE dataset. ``ran_at`` exists ONLY in this live envelope;
stored artifacts (run cards, audit bundles) are timestamp-free. Receipts are
checkable: pass the envelope to ``verify_report``'s ``receipts`` argument and
a fabricated/mismatched receipt is rejected against stored state.

Wave 2 evals batch (R5 #2/#11, R2 #13, R4 #8):

* ``certify_answer`` / ``answer_delta`` — run-pinned metric receipts
  (``studio/metric_receipts.py``): certifying an answer pins
  ``{metric_id, definition_hash, as_of (the data version), data_hash}`` for
  every metric it used — NO metric registry, the pin is a byproduct. The
  era-mixing detector flags a YoY-style window whose receipts carry two
  definition hashes. Re-running a certified answer on a new as-of emits the
  new receipts, the delta vs the old ones, and Wave 1's ``explain()``
  composition as the data-version diff — deterministic facts only, never
  causal language.
* ``verify_report`` claims also accept the dbt-eval shape
  ``{"claim_type": "sql_eval", "sql": ..., "claim_id": ...}``: the agent SQL
  is graded against the STORED sql assertion
  (``studio/eval_sets.add_sql_claim``) by recomputing the assertion's
  ground truth on the pinned version through the SAME read-only sandbox as
  ``query_dataset`` and comparing row-sets order-insensitively with float
  tolerance — so grading on a HELD-OUT later version defeats literal-paste
  gaming while correct SQL keeps passing.

Usage::

    python -m studio.mcp_server [--root LAKE_ROOT]

Lake root default: ``$AGENTANALYSE_LAKE_ROOT`` or ``./datalake`` (never commit
data; the default root is gitignored).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from studio.actions import list_actions as _registry_list_actions
from studio.charts import CHART_KINDS, make_chart
from studio.datalake import DataLake
from studio.receipts import RECEIPT_TOOLS, attach_receipt

INGEST_ROOT_ENV = "STUDIO_INGEST_ROOT"
from studio.prep_session import PrepSession

__all__ = [
    "DEFAULT_LAKE_ROOT",
    "LAKE_ROOT_ENV",
    "SERVER_NAME",
    "SERVER_VERSION",
    "StudioMCP",
    "StudioTools",
    "ToolArgumentError",
    "agent_report_from_claims",
    "main",
    "summarize_harness",
]

SERVER_NAME = "agentml-studio"
SERVER_VERSION = "0.1.0"
DEFAULT_PROTOCOL_VERSION = "2025-06-18"
LAKE_ROOT_ENV = "AGENTANALYSE_LAKE_ROOT"
DEFAULT_LAKE_ROOT = "datalake"

#: Round 7 P0.1 — operator-only escape hatch: when set (e.g. "1"), the MCP
#: server accepts audited `force` overrides; otherwise model-side force
#: arguments are rejected with an actionable error.
ALLOW_FORCE_ENV = "AGENTML_ALLOW_FORCE"

#: trimmed run_harness result: the full orchestrator dict minus the compiled
#: prompts / schema contracts (industry, sub_domain, gate failures, findings).
_FINDING_NOTE_FIELDS = ("finding_id", "severity", "title")


class ToolArgumentError(ValueError):
    """Invalid tools/call arguments (mapped to JSON-RPC -32602)."""


class _MethodNotFound(Exception):
    """Unknown request method (mapped to JSON-RPC -32601)."""


# ---------------------------------------------------------------------------
# argument validators (JSON-RPC -32602 territory)
# ---------------------------------------------------------------------------


def _require_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolArgumentError(f"argument {key!r} must be a non-empty string")
    return value


def _optional_bool(args: dict[str, Any], key: str, default: bool = False) -> bool:
    value = args.get(key, default)
    if not isinstance(value, bool):
        raise ToolArgumentError(f"argument {key!r} must be a boolean, got {value!r}")
    return value


def _optional_int(args: dict[str, Any], key: str, default: int | None = None) -> int | None:
    value = args.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolArgumentError(f"argument {key!r} must be an integer, got {value!r}")
    return value


def _optional_dict(args: dict[str, Any], key: str) -> dict[str, Any]:
    value = args.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ToolArgumentError(
            f"argument {key!r} must be an object, got {type(value).__name__}"
        )
    return value


def _clean_load_kwargs(load_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop keys that would collide with the register_file/register_url signature."""
    reserved = {"name", "path", "url", "replace"}
    return {key: value for key, value in load_kwargs.items() if key not in reserved}


# ---------------------------------------------------------------------------
# claims -> AgentReport (the verify_report argument normalization)
# ---------------------------------------------------------------------------


def _claim_strings(claim: dict[str, Any], keys: tuple[str, ...], index: int) -> list[str]:
    for key in keys:
        if key not in claim:
            continue
        value = claim[key]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
            return [item for item in value if item.strip()]
        raise ToolArgumentError(
            f"claims[{index}].{key} must be a string or a list of strings, got {value!r}"
        )
    raise ToolArgumentError(f"claims[{index}] is missing one of the keys {list(keys)}")


def _metric_claim(claim: dict[str, Any], index: int) -> dict[str, Any]:
    name = None
    for key in ("name", "metric", "metric_name"):
        value = claim.get(key)
        if isinstance(value, str) and value.strip():
            name = value.strip()
            break
    if name is None:
        raise ToolArgumentError(
            f"claims[{index}] looks like a declared-metric claim but carries no "
            "'name' (nor 'metric'/'metric_name'); e.g. {\"name\": \"row_count\", \"value\": 42}"
        )
    computation = claim.get("computation")
    return {
        "name": name,
        "value": claim.get("value"),
        "computation": computation if isinstance(computation, str) else None,
    }


def _checklist_claim(claim: dict[str, Any], index: int) -> dict[str, Any]:
    item_id = claim.get("item_id")
    if not isinstance(item_id, str) or not item_id.strip():
        raise ToolArgumentError(f"claims[{index}].item_id must be a non-empty string")
    satisfied = claim.get("satisfied", claim.get("value"))
    if not isinstance(satisfied, bool):
        raise ToolArgumentError(f"claims[{index}] needs a boolean 'satisfied' for a checklist claim")
    return {"item_id": item_id.strip(), "satisfied": satisfied}


def _sql_eval_claim_types() -> frozenset[str]:
    """The claim_type spellings that mark a dbt-eval SQL assertion grade."""
    return frozenset({"sql_eval", "sql_assertion"})


def _split_sql_eval_claims(claims: Any) -> tuple[Any, list[tuple[int, dict[str, Any]]]]:
    """Split dbt-eval sql_eval claims out of the verify_report claims argument.

    A sql_eval claim is NOT an agent_report claim (verification.py's registry
    is fixed-name-only — R4 #8): it is extracted here (with its ORIGINAL
    index, for actionable errors) and graded against a stored assertion
    instead. Everything else passes to ``agent_report_from_claims`` untouched;
    a non-list claims argument passes through whole.
    """
    if not isinstance(claims, list):
        return claims, []
    report_claims: list[Any] = []
    sql_evals: list[tuple[int, dict[str, Any]]] = []
    for index, item in enumerate(claims):
        if (
            isinstance(item, dict)
            and str(item.get("claim_type") or item.get("type") or "").strip().lower()
            in _sql_eval_claim_types()
        ):
            sql_evals.append((index, item))
        else:
            report_claims.append(item)
    return report_claims, sql_evals


def agent_report_from_claims(claims: Any) -> Any:
    """Normalize the MCP/CLI ``claims`` argument into an ``AgentReport``.

    Accepted shapes (superset of the POST /verify ``agent_report``):

    * a dict carrying any of the agent_report field names
      (declared_metrics / gates_acknowledged / checklist_item_ids /
      assumptions_made / leakage_columns_avoided) -> validated as the full
      report (exact POST /verify body);
    * any other dict -> treated as ONE claim;
    * a list -> each item is one claim:
      - ``{"name"|"metric", "value"}``             -> declared metric
        (row_count, column_count, mean:<col>, null_ratio:<col>,
        positive_class_count:<col>, class_distribution:<col>);
      - a bare string / ``{"gate_ids": [...]}``    -> gates acknowledged;
      - ``{"item_id", "satisfied"}``                -> checklist satisfaction claim;
      - ``{"claim_type": "leakage_columns_avoided", "columns": [...]}``;
      - ``{"claim_type": "assumption", ...}``      -> recorded assumption.
    """
    from services.orchestrator_service.verification import AgentReport

    if isinstance(claims, dict):
        report_keys = {
            "declared_metrics",
            "gates_acknowledged",
            "checklist_item_ids",
            "assumptions_made",
            "leakage_columns_avoided",
        }
        if report_keys & set(claims):
            try:
                return AgentReport.model_validate(claims)
            except ValidationError as exc:
                raise ToolArgumentError(f"claims object is not a valid agent_report: {exc}") from None
        return agent_report_from_claims([claims])
    if not isinstance(claims, list):
        raise ToolArgumentError(
            "claims must be a list of claim dicts (or one POST /verify agent_report "
            f"object), got {type(claims).__name__}"
        )

    declared: list[dict[str, Any]] = []
    gates: list[str] = []
    checklist: list[dict[str, Any]] = []
    assumptions: list[str] = []
    leakage: list[str] = []
    for index, claim in enumerate(claims):
        if isinstance(claim, str):
            gates.append(claim)
            continue
        if not isinstance(claim, dict):
            raise ToolArgumentError(
                f"claims[{index}] must be a dict or a gate-id string, got {type(claim).__name__}"
            )
        claim_type = str(claim.get("claim_type") or claim.get("type") or "").strip().lower()
        if claim_type in ("declared_metric", "metric", "declared_metrics"):
            declared.append(_metric_claim(claim, index))
        elif claim_type in ("gates_acknowledged", "gate", "gates"):
            gates.extend(_claim_strings(claim, ("gate_ids", "gates", "gate_id", "value"), index))
        elif claim_type in ("checklist_item", "checklist", "checklist_item_ids"):
            checklist.append(_checklist_claim(claim, index))
        elif claim_type in ("leakage_columns_avoided", "leakage"):
            leakage.extend(_claim_strings(claim, ("columns", "leakage_columns_avoided", "value"), index))
        elif claim_type in ("assumption", "assumptions_made"):
            assumptions.extend(_claim_strings(claim, ("assumption", "assumptions", "text", "value"), index))
        elif "item_id" in claim:
            checklist.append(_checklist_claim(claim, index))
        elif any(key in claim for key in ("name", "metric", "metric_name")):
            declared.append(_metric_claim(claim, index))
        elif any(key in claim for key in ("gate_id", "gate_ids", "gates_acknowledged", "gates")):
            gates.extend(
                _claim_strings(claim, ("gate_id", "gate_ids", "gates_acknowledged", "gates"), index)
            )
        elif "leakage_columns_avoided" in claim:
            leakage.extend(_claim_strings(claim, ("leakage_columns_avoided",), index))
        elif any(key in claim for key in ("assumption", "assumptions_made", "text")):
            assumptions.extend(_claim_strings(claim, ("assumption", "assumptions_made", "text"), index))
        else:
            raise ToolArgumentError(
                f"claims[{index}]={claim!r} is not a recognized claim shape; supported: "
                "{\"name\"/\"metric\", \"value\"} declared metric (row_count, column_count, "
                "mean:<col>, null_ratio:<col>, positive_class_count:<col>, class_distribution:<col>), "
                "a gate-id string or {\"gate_ids\": [...]}, {\"item_id\", \"satisfied\"}, "
                "{\"claim_type\": \"leakage_columns_avoided\", \"columns\": [...]}, or "
                "{\"claim_type\": \"assumption\", ...}"
            )
    return AgentReport(
        declared_metrics=declared,  # type: ignore[arg-type]
        gates_acknowledged=list(dict.fromkeys(gates)),
        checklist_item_ids=checklist,  # type: ignore[arg-type]
        assumptions_made=assumptions,
        leakage_columns_avoided=list(dict.fromkeys(leakage)),
    )


# ---------------------------------------------------------------------------
# harness summary (shared by the MCP tool and the CLI `harness` command)
# ---------------------------------------------------------------------------


def summarize_harness(result: dict[str, Any]) -> dict[str, Any]:
    """Trim a full ``DataLake.run_harness`` result to the essentials.

    Keeps industry / sub_domain / confidence, the failing gates, the findings
    (ids/severities/titles only) and the agent-checklist size; drops the
    compiled prompts and JSON-schema contracts that make the full result huge.
    """
    primary = result.get("primary_harness") or {}
    gates = [gate for gate in result.get("gates") or [] if isinstance(gate, dict)]
    gate_failures = [
        {
            "gate_id": gate.get("gate_id"),
            "severity": gate.get("severity"),
            "details": str(gate.get("details") or "")[:300],
            "affected_columns": list(gate.get("affected_columns") or [])[:12],
        }
        for gate in gates
        if gate.get("passed") is False
    ]
    findings = [
        {field: finding.get(field) for field in _FINDING_NOTE_FIELDS}
        # Critical findings carry their evidence so an agent cannot wave them away.
        | ({"affected_columns": list(finding.get("affected_columns") or [])[:12],
            "recommended_action": str(finding.get("recommended_action") or "")[:400]}
           if finding.get("severity") == "critical" else {})
        for finding in result.get("findings") or []
        if isinstance(finding, dict)
    ]
    return {
        "dataset": result.get("dataset"),
        "version": result.get("version"),
        "industry": result.get("industry"),
        "sub_domain": result.get("sub_domain"),
        "confidence": result.get("confidence"),
        "cached": bool(result.get("cached")),
        "ran_at": result.get("ran_at"),
        "gates_total": len(gates),
        "gate_failures": gate_failures,
        "findings": findings,
        "agent_checklist_count": len(primary.get("agent_checklist") or []),
    }


# ---------------------------------------------------------------------------
# StudioTools — the 12 tools, transport-agnostic
# ---------------------------------------------------------------------------


class StudioTools:
    """The studio tool implementations (one place; MCP and CLI both call these)."""

    def __init__(self, lake: DataLake) -> None:
        self.lake = lake
        self.session = PrepSession(lake)

    # ---- liveness / inventory ------------------------------------------------
    def ping(self) -> dict[str, Any]:
        return {"pong": True}

    def list_datasets(self) -> list[dict[str, Any]]:
        return [handle.model_dump() for handle in self.lake.list_datasets()]

    # ---- ingest ----------------------------------------------------------------
    def ingest_file(
        self,
        name: str,
        path: str,
        replace: bool = False,
        append: bool = False,
        load_kwargs: dict[str, Any] | None = None,
        target: str | None = None,
    ) -> dict[str, Any]:
        # ``append`` is the CLI's --append seam (Fix Wave 7, P3/P5): the file
        # lands as the NEXT version of an existing dataset. Not (yet) exposed
        # on the MCP tool schema — the operator surface shipped first.
        handle = self.lake.register_file(
            name, path, replace=replace, append=append, target=target, **(load_kwargs or {})
        )
        result = handle.model_dump()
        result["dictionary_pointer"] = self._dictionary_pointer(name)
        return result

    def ingest_url(
        self,
        name: str,
        url: str,
        replace: bool = False,
        append: bool = False,
        load_kwargs: dict[str, Any] | None = None,
        target: str | None = None,
    ) -> dict[str, Any]:
        return self.lake.register_url(
            name, url, replace=replace, append=append, target=target, **(load_kwargs or {})
        ).model_dump()

    def _dictionary_pointer(self, name: str) -> dict[str, Any]:
        dictionary = self.lake.dictionary(name)
        return {
            "dataset": dictionary.dataset,
            "industry": dictionary.industry,
            "sub_domain": dictionary.sub_domain,
            "columns": [entry.name for entry in dictionary.columns],
            "via": f"get_dictionary(name={name!r})",
        }

    # ---- dictionary / harness ----------------------------------------------------
    def get_dictionary(self, name: str) -> dict[str, Any]:
        return self.lake.dictionary(name).model_dump()

    def run_harness(self, name: str, refresh: bool = False) -> dict[str, Any]:
        return summarize_harness(self.lake.run_harness(name, refresh=refresh))

    # ---- actions -----------------------------------------------------------------
    def list_actions(self) -> list[dict[str, Any]]:
        return [spec.model_dump() for spec in _registry_list_actions()]

    def suggest_actions(self, name: str, limit: int = 10) -> list[dict[str, Any]]:
        return self.session.suggest(name, limit=limit)

    def apply_action(
        self,
        name: str,
        action_id: str,
        params: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        return self.session.apply(name, action_id, params, force=force).model_dump()

    def get_lineage(self, name: str) -> list[dict[str, Any]]:
        return [entry.model_dump() for entry in self.lake.get_lineage(name)]

    # ---- charts --------------------------------------------------------------------
    def make_chart(
        self,
        name: str,
        kind: str,
        columns: list[str] | str | None = None,
        version: int | None = None,
    ) -> dict[str, Any]:
        return make_chart(self.lake, name, kind, columns=columns, version=version)

    # ---- verification ------------------------------------------------------------------
    def verify_report(self, name: str, claims: Any, version: int | None = None,
                      receipts: Any = None) -> dict[str, Any]:
        """Mirror the orchestrator POST /verify semantics on a stored dataset.

        Re-runs the deterministic harness on the dataset's stored rows (the same
        rows any studio report describes), forcing the dataset's ROUTED industry,
        then cross-checks every claim via ``HarnessOrchestrator.verify_agent_report``
        — the exact internal function the FastAPI endpoint calls. Claims the
        harness cannot recompute come back ``unverifiable``, never ``verified``.

        ``version`` (optional) pins WHICH stored version the claims are checked
        against — a claim about an intermediate state ("after dedup there were
        8,412 rows") is recomputed on that version's stored rows, using the
        runs-cached harness run for that version (the sqlite ``runs`` row the
        save seeded, engine-fingerprint-verified on load). Default None =
        latest, the previous behavior unchanged.

        ``receipts`` (optional, Wave 1) authenticates answer receipts — the
        provenance envelopes attached to MCP tool responses — against stored
        state: each is recomputed (dataset, version, content hash prefix,
        engine fingerprint, gate summary) and reported under
        ``receipt_checks`` as verified/rejected. This is the enforcement
        backstop for receipt-cited answers: a fabricated or mismatched
        receipt is rejected, never silently accepted.

        dbt-eval SQL assertions (Wave 2, R4 #8): a claim item of the shape
        ``{"claim_type": "sql_eval", "sql": "<agent SQL>", "claim_id" |
        "assertion_id": "<stored sql assertion>"}`` is NOT an agent_report
        claim — it is graded against the STORED assertion (studio/eval_sets)
        on the SAME pinned version: the assertion's ground-truth SQL and the
        agent's SQL both run through the query_dataset sandbox, and the
        agent's row-set is compared to the recomputed truth order-
        insensitively with float tolerance. Graded results are appended to
        the response claims (``claim_type: "sql_eval:<id>"``) and counted in
        the summary — the dbt-evals pattern: assertions on agent SQL, graded
        on the held-out version.
        """
        from services.orchestrator_service.orchestrator import HarnessOrchestrator
        from services.orchestrator_service.verification import VerifyAgentReportRequest

        report_claims, sql_evals = _split_sql_eval_claims(claims)
        industry = self.lake.run_harness(name, version=version).get("industry")
        rows = self.lake.get_rows(name, version)
        report = agent_report_from_claims(report_claims)
        request = VerifyAgentReportRequest(
            industry=str(industry or "general"),
            dataset_name=name,
            sample_rows=rows,
            agent_report=report,
        )
        response = HarnessOrchestrator().verify_agent_report(request).model_dump(mode="json")
        for index, item in sql_evals:
            sql = item.get("sql")
            if not isinstance(sql, str) or not sql.strip():
                raise ToolArgumentError(
                    f"claims[{index}].sql must be a non-empty string for a sql_eval claim"
                )
            claim_id = item.get("claim_id") if item.get("claim_id") is not None else item.get("assertion_id")
            if not isinstance(claim_id, str) or not claim_id.strip():
                raise ToolArgumentError(
                    f"claims[{index}] must reference the stored sql assertion via "
                    "'claim_id' (or 'assertion_id')"
                )
            from studio import eval_sets

            graded = eval_sets.grade_agent_sql(
                self.lake, name, sql=sql, claim_id=claim_id, version=version
            )
            response["claims"].append(
                {
                    "claim_type": f"sql_eval:{claim_id}",
                    "claim_summary": graded["message"],
                    "status": graded["status"],
                    "evidence": graded.get("evidence") or {},
                }
            )
            response["summary"][graded["status"]] = (
                response["summary"].get(graded["status"], 0) + 1
            )
        if receipts is not None:
            from studio import receipts as receipt_module

            if not isinstance(receipts, list):
                raise ToolArgumentError("receipts must be a list of receipt objects")
            checks = [receipt_module.verify_receipt(self.lake, receipt) for receipt in receipts]
            response["receipt_checks"] = {
                "summary": {
                    "verified": sum(1 for check in checks if check["status"] == "verified"),
                    "rejected": sum(1 for check in checks if check["status"] == "rejected"),
                },
                "checks": checks,
            }
        return response

    # ---- ML-readiness score (Wave 1, Item 3) -----------------------------------------
    def ml_test_score(self, name: str, version: int | None = None) -> dict[str, Any]:
        """ML-readiness score (Breck-aligned, covering N of 28 tests) — honest by design.

        Joins the sqlite-cached gate run (Data/Model slots through the frozen
        gate->Breck mapping), the ``verify_training_run`` replay of stored
        training reports (Infra: training is reproducible) and stored
        ``monitor_model`` results (Monitoring). Deterministic from stored
        state; never claims full Breck coverage. See studio/ml_test_score.py.
        """
        from studio.ml_test_score import compute_ml_test_score

        return compute_ml_test_score(self.lake, name, version)

    # ---- finance auditor bundle export (Wave 1, Item 4) ------------------------------
    def audit_bundle(self, name: str, version: int | None = None) -> dict[str, Any]:
        """One replayable evidence artifact for auditors (markdown + json sidecars).

        Receipts for every included number, gate failures as the flagged
        exceptions, deterministic /verify recomputation of the headline
        numbers, and the lineage chain reference — byte-identical on
        regeneration. An evidence artifact for auditors, NEVER an "audited"
        opinion. See studio/receipts.py.
        """
        from studio.receipts import export_audit_bundle

        return export_audit_bundle(self.lake, name, version)

    # ---- certified answers: run-pinned metric receipts (Wave 2, Item 1) -------------
    def certify_answer(
        self,
        name: str,
        answer_id: str,
        metrics: list[dict[str, Any]],
        version: int | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Certify an answer: pin {metric_id, definition_hash, as_of, data_hash} per metric.

        The zero-registry metric pin (R5 #2, the "net sales ×6" case): the
        pin is a BYPRODUCT of certifying — no YAML registry, no upfront
        config. Each metric's definition is a single read-only SELECT over
        ``data``; its value is recomputed through the query_dataset sandbox
        (a declared value that does not reproduce refuses the
        certification). The certificate persists timestamp-free in the
        dataset's ``answer_certificates.json``; era mixing (the YoY answer
        that spans two definition hashes) is flagged on it. See
        studio/metric_receipts.py.
        """
        from studio.metric_receipts import certify_answer

        return certify_answer(
            self.lake, name, answer_id, metrics, version=version, note=note
        )

    # ---- explained metric movement (Wave 2, Item 2) ----------------------------------
    def answer_delta(
        self,
        name: str,
        answer_id: str,
        to_version: int | None = None,
        metrics: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Re-run a certified answer on a new as-of: receipt delta + explain() diff.

        "Answer once, replay forever" (Report 03 F20): the certified
        definitions re-run on the new version, each metric emits its new
        receipt plus the value/data-version delta vs the old receipt, the
        era-mix check flags any definition mismatch, and Wave 1's explain()
        composition supplies the deterministic data-version diff (rows,
        schema, drift, flipped gates, findings). Deterministic facts only —
        never causal language; byte-identical on repeat. See
        studio/metric_receipts.py.
        """
        from studio.metric_receipts import answer_delta

        return answer_delta(
            self.lake, name, answer_id, to_version=to_version, metric_definitions=metrics
        )


    # ---- modelling -------------------------------------------------------------------
    def _manifest_dir(self, name: str) -> Path:
        path = self.lake._dataset_dir(self.lake._validate_name(name)) / "manifests"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def split_dataset(
        self, name: str, target: str, group_column: str | None = None, time_column: str | None = None,
        test_fraction: float = 0.2, seed: int = 0,
    ) -> dict[str, Any]:
        """Leakage-safe train/test split of the latest version, saved as a hashed manifest."""
        from libs.harness_core.training_split import build_split_manifest, entity_overlap_warning, split_warnings

        version = self.lake.latest_version(name)
        rows = self.lake.get_snapshot_rows(name, version)
        manifest = build_split_manifest(name, version, rows, target=target, test_fraction=test_fraction,
                                        seed=seed, group_column=group_column, time_column=time_column)
        manifest_id = manifest.manifest_hash[:16]
        (self._manifest_dir(name) / f"{manifest_id}.json").write_text(
            manifest.model_dump_json(), encoding="utf-8")
        return {
            "manifest_id": manifest_id, "version": version, "target": target,
            "group_column": group_column, "time_column": time_column,
            "train_rows": len(manifest.train_indices), "test_rows": len(manifest.test_indices),
            "excluded_rows": len(manifest.excluded),
            "warnings": [*split_warnings(manifest), *entity_overlap_warning(rows, name, group_column)],
        }

    def train_model(self, name: str, manifest_id: str, config: dict[str, Any]) -> dict[str, Any]:
        """Train guarded baselines on a saved split; returns scores, never raw predictions."""
        from libs.harness_core.training_split import SplitManifest
        from studio.trainer import TrainingConfig, train_baseline

        if not manifest_id.isalnum():
            raise ToolArgumentError("manifest_id must be the id returned by split_dataset")
        path = self._manifest_dir(name) / f"{manifest_id}.json"
        if not path.exists():
            raise ToolArgumentError(f"no split {manifest_id!r} for {name!r}; call split_dataset first")
        manifest = SplitManifest.model_validate_json(path.read_text(encoding="utf-8"))
        try:
            training = TrainingConfig.model_validate(config)
        except ValidationError as exc:
            raise ToolArgumentError(f"invalid training config: {exc.errors()[0].get('msg')}") from None
        report = train_baseline(self.lake.get_snapshot_rows(name, manifest.version), manifest, training)
        models = self._manifest_dir(name).parent / "models"
        models.mkdir(exist_ok=True)
        report_path = models / f"{manifest_id}-{len(list(models.glob(manifest_id + '-*.json'))) + 1}.json"
        report_path.write_text(json.dumps(report, default=str), encoding="utf-8")
        test = report["test"]
        return {
            "industry": report["industry"], "selected": report["selected"],
            "selection_metric": report["selection_metric"],
            # version pin (Wave 1): the receipt envelope on this response must
            # describe the version the model trained on, not the lake's latest
            "version": manifest.version,
            "candidates": [{"candidate": c.get("candidate"), "status": c.get("status"),
                            "scores": c.get("scores")} for c in report["validation"]],
            "test": {"support": test["support"], "scores": test["scores"],
                     "subgroups": test["subgroups"][:20]},
            "warnings": report.get("warnings", []),
            "report": report_path.name,
        }


    # ---- understanding ---------------------------------------------------------------
    def explore_dataset(self, name: str, target: str | None = None) -> dict[str, Any]:
        """Grain, keys, time span, column health, missingness, monthly jumps, target links."""
        from studio.eda import explore

        return explore(self.lake.get_rows(name), target=target).to_dict()

    def compare_versions(self, name: str, reference_version: int, current_version: int | None = None,
                         target: str | None = None) -> dict[str, Any]:
        """Schema, drift, unseen categories, shared rows and adversarial AUC between two versions."""
        from studio.shift import compare

        current_version = current_version or self.lake.latest_version(name)
        return compare(self.lake.get_rows(name, reference_version), self.lake.get_rows(name, current_version),
                       target=target).to_dict()


# ---------------------------------------------------------------------------
# tool schemas (tools/list)
# ---------------------------------------------------------------------------

_LOAD_KWARGS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "loader options forwarded to libs.harness_core.tabular_io.load_rows",
    "properties": {
        "max_rows": {"type": "integer", "minimum": 1, "description": "hard cap on rows loaded"},
        "delimiter": {"type": "string", "description": "None = sniff (comma > tab > whitespace)"},
        "has_header": {"type": "boolean", "description": "None = sniff the first row"},
        "synthetic_header": {"type": "string", "description": "comma-joined names when the file has no header"},
        "sheet": {"type": "string", "description": "xlsx worksheet name (defaults to the first sheet; ignored for csv/tsv)"},
    },
    "additionalProperties": False,
}


def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _tool_specs() -> list[dict[str, Any]]:
    name_prop = {"type": "string", "description": "dataset name in the lake"}
    tools = [
        {
            "name": "ping",
            "description": 'Liveness check; returns {"pong": true}.',
            "inputSchema": _schema({}, []),
        },
        {
            "name": "list_datasets",
            "description": "List all datasets registered in the studio data lake.",
            "inputSchema": _schema({}, []),
        },
        {
            "name": "ingest_file",
            "description": (
                "Ingest a local csv/tsv/zip file as a new lake dataset: stores version 1, profiles it, "
                "runs the full harness snapshot and seeds the auto data dictionary. Returns the "
                "DatasetHandle fields plus a 'dictionary_pointer'."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "path": {"type": "string", "description": "path to a local csv/tsv/zip file"},
                    "replace": {
                        "type": "boolean",
                        "default": False,
                        "description": "overwrite an existing dataset of this name",
                    },
                    "load_kwargs": _LOAD_KWARGS_SCHEMA,
                    "target": {"type": "string", "description": "label column to pin (enables leakage screens)"},
                },
                ["name", "path"],
            ),
        },
        {
            "name": "ingest_url",
            "description": (
                "Download a csv/tsv/zip dataset from a URL and register it in the lake "
                "(returns the DatasetHandle)."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "url": {"type": "string", "description": "http(s) URL of a csv/tsv/zip file"},
                    "replace": {"type": "boolean", "default": False},
                    "load_kwargs": _LOAD_KWARGS_SCHEMA,
                    "target": {"type": "string", "description": "label column to pin (enables leakage screens)"},
                },
                ["name", "url"],
            ),
        },
        {
            "name": "explore_dataset",
            "description": (
                "Understand a dataset before modelling: what one row is (grain, primary key), the repeating "
                "entity, time span, per-column health (missing, constant, outliers, numbers stored as text, "
                "imbalance), columns that go missing together or whose missingness predicts the target, "
                "monthly jumps, target links by value with leak flags, redundant columns."
            ),
            "inputSchema": _schema({"name": name_prop, "target": {"type": "string"}}, ["name"]),
        },
        {
            "name": "compare_versions",
            "description": (
                "Compare two versions of a dataset (e.g. last month vs this month): schema changes, per-feature "
                "drift (Wasserstein / Jensen-Shannon, 0.1 = drifted; PSI), unseen categories, rows in both, "
                "conflicting labels, and how well a model tells the versions apart."
            ),
            "inputSchema": _schema({"name": name_prop, "reference_version": {"type": "integer", "minimum": 1},
                                    "current_version": {"type": "integer", "minimum": 1},
                                    "target": {"type": "string"}}, ["name", "reference_version"]),
        },
        {
            "name": "split_dataset",
            "description": (
                "Create a leakage-safe train/test split of a dataset's latest version. Use group_column "
                "for repeated entities (customer_id) and time_column for out-of-time tests. Returns a "
                "manifest_id for train_model plus warnings about weak splits."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "target": {"type": "string", "description": "label column"},
                    "group_column": {"type": "string"},
                    "time_column": {"type": "string"},
                    "test_fraction": {"type": "number", "minimum": 0.05, "maximum": 0.5, "default": 0.2},
                    "seed": {"type": "integer", "default": 0},
                },
                ["name", "target"],
            ),
        },
        {
            "name": "train_model",
            "description": (
                "Train and compare guarded baseline models (naive, linear, optional LightGBM boosting) on "
                "a split from split_dataset. Leaky and protected columns are refused. config: {task: "
                "classification|regression, features: [...], boosting?: bool, discover?: bool, "
                "confirmed_features?: [...], allow_protected?: bool, group_report?: column}."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "manifest_id": {"type": "string"},
                    "config": {"type": "object", "description": "TrainingConfig fields"},
                },
                ["name", "manifest_id", "config"],
            ),
        },
        {
            "name": "query_dataset",
            "description": (
                "Run ONE read-only SQL SELECT (DuckDB dialect) over a dataset exposed as table `data`. "
                "Fast on millions of rows: use it for EDA (counts, group-bys, distributions, joins of "
                "data with itself) instead of pulling rows. Returns at most max_rows rows."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "sql": {"type": "string", "description": "a single SELECT over table data"},
                    "max_rows": {"type": "integer", "minimum": 1, "maximum": 5000, "default": 200},
                },
                ["name", "sql"],
            ),
        },
        {
            "name": "get_dictionary",
            "description": (
                "Auto data dictionary for one dataset: per-column dtype, semantic tags, null ratio, "
                "unique count, sample values and harness domain notes."
            ),
            "inputSchema": _schema({"name": name_prop}, ["name"]),
        },
        {
            "name": "run_harness",
            "description": (
                "Run (sqlite-cached) the full industry harness on the dataset's latest version; "
                "returns a trimmed summary: industry, sub_domain, gate failures, finding "
                "ids/severities/titles and the agent-checklist size."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "refresh": {
                        "type": "boolean",
                        "default": False,
                        "description": "bypass the sqlite runs cache and re-run the full harness",
                    },
                },
                ["name"],
            ),
        },
        {
            "name": "list_actions",
            "description": (
                "List the registered preprocessing actions: action_id, category, title, description, "
                "params_schema and whether the action is harness-guarded."
            ),
            "inputSchema": _schema({}, []),
        },
        {
            "name": "suggest_actions",
            "description": (
                "Harness-driven preprocessing suggestions for a dataset (sentinels, leakage, duplicates, "
                "PHI gates, dirty numerics, split keys); every reason cites the finding/gate id it came from."
            ),
            "inputSchema": _schema(
                {"name": name_prop, "limit": {"type": "integer", "minimum": 1, "default": 10}},
                ["name"],
            ),
        },
        {
            "name": "apply_action",
            "description": (
                "Apply one preprocessing action through the guarded executor (block rules: B1 newly-failing "
                "blocker gates, B2 resolved-target loss, B3 emptied dataset). Allowed applies save a new "
                "version + lineage + reviewable pandas code; blocked applies record lineage only."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "action_id": {"type": "string", "description": "one of the list_actions action_ids"},
                    "params": {
                        "type": "object",
                        "description": "action parameters (see list_actions params_schema)",
                        "additionalProperties": True,
                    },
                },
                ["name", "action_id"],
            ),
        },
        {
            "name": "get_lineage",
            "description": (
                "Full transformation lineage of a dataset: one record per applied action (blocked applies "
                "included) with params, row/column diffs, gate/findings diffs and the emitted code."
            ),
            "inputSchema": _schema({"name": name_prop}, ["name"]),
        },
        {
            "name": "make_chart",
            "description": (
                "Build a self-contained Vega-Lite v5 chart spec (inline data values) for a dataset: "
                "histogram, bar, time_series, scatter, box, correlation, missingness or profile_dashboard."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "kind": {"type": "string", "enum": list(CHART_KINDS)},
                    "columns": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": "column(s) to chart; null = auto-pick from the profile",
                    },
                    "version": {
                        "type": ["integer", "null"],
                        "description": "dataset version to chart; null = latest",
                    },
                },
                ["name", "kind"],
            ),
        },
        {
            "name": "verify_report",
            "description": (
                "Re-run the deterministic harness on the dataset's rows and cross-check the agent's "
                "claims (verified / rejected / unverifiable, each with evidence) — the orchestrator "
                "POST /verify semantics (services/orchestrator_service/app.py). Pass 'version' to "
                "check claims against a STORED intermediate version instead of the latest. Pass "
                "'receipts' to authenticate answer receipts (the provenance envelopes attached to "
                "tool responses) against stored state — fabricated or mismatched receipts are rejected."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "version": {
                        "type": "integer",
                        "description": (
                            "optional stored version the claims are recomputed against "
                            "(default: the latest version)"
                        ),
                    },
                    "claims": {
                        "type": "array",
                        "items": {},
                        "description": (
                            "claims to verify. Each item: {\"name\", \"value\"} declared metric "
                            "(row_count, column_count, mean:<col>, null_ratio:<col>, "
                            "positive_class_count:<col>, class_distribution:<col>); a gate-id string "
                            "(gates acknowledged); {\"item_id\", \"satisfied\"} checklist claim; "
                            "{\"claim_type\": \"leakage_columns_avoided\", \"columns\": [...]}; "
                            "{\"claim_type\": \"assumption\", ...}; or (dbt-eval, Wave 2) "
                            "{\"claim_type\": \"sql_eval\", \"sql\": \"<one read-only SELECT over "
                            "table data>\", \"claim_id\": \"<a stored sql assertion>\"} — graded "
                            "against the assertion's recomputed ground truth on the SAME version, "
                            "order-insensitively with float tolerance. A single POST /verify "
                            "agent_report object is accepted too."
                        ),
                    },
                    "receipts": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "optional answer receipts to authenticate: the {tool, dataset, version, "
                            "content_hash, engine_fingerprint, gate_summary} envelopes attached to "
                            "tool responses. Each is recomputed against stored state and reported "
                            "under receipt_checks (verified / rejected with problems)."
                        ),
                    },
                },
                ["name", "claims"],
            ),
        },
        {
            "name": "ml_test_score",
            "description": (
                "ML-readiness score (Breck-aligned, covering up to 7 of 28 tests) for a dataset "
                "version — honestly labeled, never claiming full Breck coverage. Joins the cached "
                "gate run (Data/Model slots via a frozen gate->Breck mapping), the deterministic "
                "verify_training_run replay of stored training reports (Infrastructure: training is "
                "reproducible) and stored monitor_model results (Monitoring). Deterministic from "
                "stored state; failing gates are named in the output."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "version": {
                        "type": "integer",
                        "description": "dataset version to score (default: the latest)",
                    },
                },
                ["name"],
            ),
        },
        {
            "name": "audit_bundle",
            "description": (
                "Export the finance auditor evidence bundle for a dataset version: one replayable "
                "artifact (markdown + json sidecars next to the data) with a receipt for every "
                "included number, gate failures as the flagged exceptions, deterministic /verify "
                "recomputation of the headline numbers, and the lineage chain reference. "
                "Byte-identical on regeneration. An evidence artifact FOR auditors — not an "
                "audit opinion, and the dataset is never 'audited'."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "version": {
                        "type": "integer",
                        "description": "dataset version to bundle (default: the latest)",
                    },
                },
                ["name"],
            ),
        },
        {
            "name": "certify_answer",
            "description": (
                "Certify an answer and pin every metric it used — {metric_id, definition_hash, "
                "as_of (the data version), data_hash} — as a byproduct: NO metric registry, no "
                "upfront config (the 'net sales defined six different ways' fix). Each metric: "
                "{metric_id, definition (one read-only SELECT over table data), version? (pin a "
                "YoY leg to another stored version), value? (the answer's declared number — "
                "re-checked against the sandbox recomputation; a mismatch refuses the "
                "certification)}. The certificate is stored timestamp-free next to the data; "
                "metrics of one window carrying different definition hashes are flagged as "
                "'two definition eras in one window' with both hashes and versions."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "answer_id": {
                        "type": "string",
                        "description": "stable identity of the certified answer",
                    },
                    "metrics": {
                        "type": "array",
                        "items": {},
                        "description": (
                            "[{\"metric_id\", \"definition\", \"version\"?, \"value\"?}] — the "
                            "metrics the answer used, in the query_dataset SQL grammar"
                        ),
                    },
                    "version": {
                        "type": "integer",
                        "description": "as-of data version certified (default: the latest)",
                    },
                    "note": {"type": "string"},
                },
                ["name", "answer_id", "metrics"],
            ),
        },
        {
            "name": "answer_delta",
            "description": (
                "Re-run a certified answer on a new as-of (the 'why did the number change' "
                "killer): emits the NEW run-pinned receipts, the per-metric delta vs the old "
                "receipts (value change + data-version movement), the era-mix check (two "
                "definition hashes in one window), and the deterministic explain() diff of the "
                "two versions (rows, schema, drift, flipped gates, findings). Deterministic "
                "facts only — never causal language; byte-identical on repeat. Pass metrics to "
                "override definitions for the re-run (the renamed-definition case)."
            ),
            "inputSchema": _schema(
                {
                    "name": name_prop,
                    "answer_id": {
                        "type": "string",
                        "description": "the answer whose stored certificate is re-run",
                    },
                    "to_version": {
                        "type": "integer",
                        "description": "the new as-of (default: the latest version)",
                    },
                    "metrics": {
                        "type": "array",
                        "items": {},
                        "description": (
                            "optional per-metric definition overrides for the re-run: "
                            "[{\"metric_id\", \"definition\"}]"
                        ),
                    },
                },
                ["name", "answer_id"],
            ),
        },
    ]

    # MCP tool annotations (Round 7 P0.1): every tool declares its safety
    # posture so hosts can enforce approval policies; destructive overrides
    # are operator-only (AGENTML_ALLOW_FORCE), never model-settable —
    # the measured anti-pattern is a model-settable fallback flag
    # (arXiv 2611.02527: 479/960 injected deletions executed).
    annotations = {
        "ping": {"readOnlyHint": True},
        "list_datasets": {"readOnlyHint": True},
        "get_dictionary": {"readOnlyHint": True},
        "query_dataset": {"readOnlyHint": True},
        "explore_dataset": {"readOnlyHint": True},
        "compare_versions": {"readOnlyHint": True},
        "split_dataset": {"readOnlyHint": False, "destructiveHint": False},
        "train_model": {"readOnlyHint": False, "destructiveHint": False},
        "run_harness": {"readOnlyHint": True},
        "list_actions": {"readOnlyHint": True},
        "suggest_actions": {"readOnlyHint": True},
        "get_lineage": {"readOnlyHint": True},
        "make_chart": {"readOnlyHint": True},
        "verify_report": {"readOnlyHint": True},
        "ml_test_score": {"readOnlyHint": True},
        "audit_bundle": {"readOnlyHint": False, "destructiveHint": False},
        "certify_answer": {"readOnlyHint": False, "destructiveHint": False},
        "answer_delta": {"readOnlyHint": True},
        "ingest_file": {"readOnlyHint": False, "destructiveHint": False},
        "ingest_url": {"readOnlyHint": False, "destructiveHint": False},
        "apply_action": {"readOnlyHint": False, "destructiveHint": True},
    }
    for spec in tools:
        ann = annotations.get(spec["name"])
        if ann:
            spec["annotations"] = dict(ann)
    return tools


# ---------------------------------------------------------------------------
# StudioMCP — JSON-RPC 2.0 over stdio
# ---------------------------------------------------------------------------


def _error_response(message_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": message_id,
        "error": {"code": code, "message": message},
    }


class StudioMCP:
    """Stdio MCP server over a :class:`StudioTools` instance."""

    def __init__(
        self,
        root: str | Path | None = None,
        lake: DataLake | None = None,
        tools: StudioTools | None = None,
        ingest_root: str | Path | None = None,
    ) -> None:
        # MCP clients are agents: ingest_file may only read under this folder.
        self.ingest_root = Path(
            ingest_root or os.environ.get(INGEST_ROOT_ENV) or Path.cwd()
        ).resolve()
        if tools is None:
            if lake is None:
                root = root or os.environ.get(LAKE_ROOT_ENV) or DEFAULT_LAKE_ROOT
                lake = DataLake(root=root)
            tools = StudioTools(lake)
        self.tools = tools
        from studio.warehouse import CONFIG_ENV

        self.warehouse_config = os.environ.get(CONFIG_ENV)
        self._specs = _tool_specs()
        if self.warehouse_config:
            self._specs.append({
                "name": "sync_warehouse",
                "description": "Refresh an operator-configured warehouse job into its versioned Studio dataset.",
                "inputSchema": {"type": "object", "properties": {"job": {"type": "string"}},
                                "required": ["job"], "additionalProperties": False},
                "annotations": {"readOnlyHint": False, "destructiveHint": False},
            })
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            spec["name"]: getattr(self, "_tool_" + spec["name"]) for spec in self._specs
        }

    # ------------------------------------------------------------------ message loop

    def handle_message(self, raw: str) -> dict[str, Any] | None:
        """Handle one raw stdin line; returns the response dict or None (notification/error-silent)."""
        try:
            message = json.loads(raw)
        except json.JSONDecodeError as exc:
            return _error_response(None, -32700, f"parse error: {exc}")
        if not isinstance(message, dict):
            return _error_response(None, -32700, "parse error: expected a JSON-RPC 2.0 object")
        method = message.get("method")
        if not isinstance(method, str) or not method.strip():
            if "id" in message:
                return _error_response(message.get("id"), -32601, "method not found: missing 'method'")
            return None  # malformed notification: ignore silently
        if "id" not in message:
            return None  # notifications never get a response (notifications/initialized accepted here)
        message_id = message.get("id")
        try:
            result = self._dispatch(method, message.get("params"))
        except _MethodNotFound as exc:
            return _error_response(message_id, -32601, f"method not found: {exc}")
        except ToolArgumentError as exc:
            return _error_response(message_id, -32602, f"invalid params: {exc}")
        except Exception as exc:  # noqa: BLE001 — the loop must survive anything
            return _error_response(message_id, -32603, f"{type(exc).__name__}: {exc}")
        return {"jsonrpc": "2.0", "id": message_id, "result": result}

    def serve(self, stdin: Any = None, stdout: Any = None) -> None:
        """Read newline-delimited JSON-RPC from stdin until EOF; write responses to stdout."""
        stream_in = stdin if stdin is not None else sys.stdin
        stream_out = stdout if stdout is not None else sys.stdout
        try:  # tolerate non-reconfigurable streams (tests, embeddings)
            stream_in.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass
        while True:
            line = stream_in.readline()
            if not line:  # EOF: exit cleanly
                return
            raw = line.strip()
            if not raw:
                continue
            response = self.handle_message(raw)
            if response is None:
                continue
            stream_out.write(json.dumps(response, ensure_ascii=True) + "\n")
            stream_out.flush()

    # ------------------------------------------------------------------ dispatch

    def _dispatch(self, method: str, params: Any) -> Any:
        if method == "initialize":
            return self._initialize_result(params)
        if method in ("notifications/initialized", "initialized"):
            return {}
        if method == "ping":
            return {}  # protocol-level ping
        if method == "tools/list":
            return {"tools": self._specs}
        if method == "tools/call":
            return self._tools_call(params)
        raise _MethodNotFound(method)

    @staticmethod
    def _initialize_result(params: Any) -> dict[str, Any]:
        params = params if isinstance(params, dict) else {}
        requested = params.get("protocolVersion")
        protocol = requested if isinstance(requested, str) and requested else DEFAULT_PROTOCOL_VERSION
        return {
            "protocolVersion": protocol,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        }

    def _tools_call(self, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            raise ToolArgumentError("tools/call params must be a JSON object")
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise ToolArgumentError("tools/call params.name must be a non-empty tool name")
        handler = self._handlers.get(name)
        if handler is None:
            raise ToolArgumentError(
                f"unknown tool {name!r}; available tools: {', '.join(sorted(self._handlers))}"
            )
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise ToolArgumentError("tools/call params.arguments must be a JSON object")
        result = handler(arguments)
        # Wave 1 receipt envelope (single choke point): every dataset-scoped
        # tool response carries ONE provenance envelope. Inventory/liveness
        # tools and non-dataset results pass through untouched; a receipt
        # computation failure degrades to a note, never a tool failure.
        result = attach_receipt(self.tools.lake, name, arguments, result)
        return {
            "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=True, default=str)}]
        }

    # ------------------------------------------------------------------ tool handlers
    # (argument validation -> StudioTools; every ToolArgumentError -> -32602)

    def _tool_ping(self, args: dict[str, Any]) -> Any:
        return self.tools.ping()

    def _tool_sync_warehouse(self, args: dict[str, Any]) -> Any:
        from contextlib import redirect_stdout

        from studio.warehouse import load_job, sync_job

        if set(args) != {"job"}:
            raise ToolArgumentError("sync_warehouse accepts only a configured job alias")
        name = _require_str(args, "job")
        job = load_job(self.warehouse_config, name)
        # Vendor login prompts must stay out of the MCP message stream.
        with redirect_stdout(sys.stderr):
            return sync_job(self.tools.lake, name, job)

    def _tool_list_datasets(self, args: dict[str, Any]) -> Any:
        return self.tools.list_datasets()

    def _tool_list_actions(self, args: dict[str, Any]) -> Any:
        return self.tools.list_actions()

    def _tool_ingest_file(self, args: dict[str, Any]) -> Any:
        load_kwargs = _clean_load_kwargs(_optional_dict(args, "load_kwargs"))
        path = Path(_require_str(args, "path")).resolve()
        if not path.is_relative_to(self.ingest_root):
            raise ToolArgumentError(
                f"argument 'path' must be inside the ingest root {str(self.ingest_root)!r} "
                f"(set ${INGEST_ROOT_ENV} or --ingest-root to change it)"
            )
        return self.tools.ingest_file(
            _require_str(args, "name"),
            str(path),
            replace=_optional_bool(args, "replace"),
            load_kwargs=load_kwargs,
            target=args.get("target") if isinstance(args.get("target"), str) else None,
        )

    def _tool_ingest_url(self, args: dict[str, Any]) -> Any:
        load_kwargs = _clean_load_kwargs(_optional_dict(args, "load_kwargs"))
        return self.tools.ingest_url(
            _require_str(args, "name"),
            _require_str(args, "url"),
            replace=_optional_bool(args, "replace"),
            load_kwargs=load_kwargs,
            target=args.get("target") if isinstance(args.get("target"), str) else None,
        )

    def _tool_explore_dataset(self, args: dict[str, Any]) -> Any:
        target = args.get("target") if isinstance(args.get("target"), str) else None
        try:
            return self.tools.explore_dataset(_require_str(args, "name"), target)
        except ValueError as exc:
            raise ToolArgumentError(str(exc)) from None

    def _tool_compare_versions(self, args: dict[str, Any]) -> Any:
        target = args.get("target") if isinstance(args.get("target"), str) else None
        try:
            return self.tools.compare_versions(_require_str(args, "name"), _optional_int(args, "reference_version"),
                                               _optional_int(args, "current_version"), target)
        except ValueError as exc:
            raise ToolArgumentError(str(exc)) from None

    def _tool_split_dataset(self, args: dict[str, Any]) -> Any:
        fraction = args.get("test_fraction", 0.2)
        if not isinstance(fraction, (int, float)) or isinstance(fraction, bool) or not 0.05 <= fraction <= 0.5:
            raise ToolArgumentError("argument 'test_fraction' must be between 0.05 and 0.5")
        optional = {key: args[key] for key in ("group_column", "time_column") if isinstance(args.get(key), str)}
        try:
            return self.tools.split_dataset(_require_str(args, "name"), _require_str(args, "target"),
                                            test_fraction=float(fraction),
                                            seed=_optional_int(args, "seed", default=0), **optional)
        except ValueError as exc:
            raise ToolArgumentError(str(exc)) from None

    def _tool_train_model(self, args: dict[str, Any]) -> Any:
        try:
            return self.tools.train_model(_require_str(args, "name"), _require_str(args, "manifest_id"),
                                          _optional_dict(args, "config"))
        except ToolArgumentError:
            raise
        except ValueError as exc:
            raise ToolArgumentError(str(exc)) from None

    def _tool_query_dataset(self, args: dict[str, Any]) -> Any:
        max_rows = _optional_int(args, "max_rows", default=200)
        if not 1 <= max_rows <= 5000:
            raise ToolArgumentError("argument 'max_rows' must be between 1 and 5000")
        try:
            return self.tools.lake.query(_require_str(args, "name"), _require_str(args, "sql"), max_rows=max_rows)
        except ValueError as exc:
            raise ToolArgumentError(str(exc)) from None

    def _tool_get_dictionary(self, args: dict[str, Any]) -> Any:
        return self.tools.get_dictionary(_require_str(args, "name"))

    def _tool_run_harness(self, args: dict[str, Any]) -> Any:
        return self.tools.run_harness(
            _require_str(args, "name"), refresh=_optional_bool(args, "refresh")
        )

    def _tool_suggest_actions(self, args: dict[str, Any]) -> Any:
        limit = _optional_int(args, "limit", default=10)
        if limit is not None and limit < 1:
            raise ToolArgumentError(f"argument 'limit' must be >= 1, got {limit}")
        return self.tools.suggest_actions(_require_str(args, "name"), limit=limit or 10)

    def _tool_apply_action(self, args: dict[str, Any]) -> Any:
        params = args.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ToolArgumentError("argument 'params' must be a JSON object")
        # Round 7 P0.1: `force` is OPERATOR-ONLY. The input schema no longer
        # advertises it; a model sending it anyway is rejected unless the
        # operator exported AGENTML_ALLOW_FORCE=1 in this server's
        # environment (model-settable fallback flags are the measured
        # anti-pattern — arXiv 2611.02527). The CLI keeps --force because a
        # human types it.
        force = _optional_bool(args, "force")
        if force and not os.environ.get(ALLOW_FORCE_ENV):
            raise ToolArgumentError(
                "'force' is operator-only: blocked actions cannot be overridden from the "
                "model side. Export AGENTML_ALLOW_FORCE=1 in the server environment "
                "to permit audited overrides via MCP, or use the CLI --force flag."
            )
        return self.tools.apply_action(
            _require_str(args, "name"),
            _require_str(args, "action_id"),
            params=params,
            force=force,
        )

    def _tool_get_lineage(self, args: dict[str, Any]) -> Any:
        return self.tools.get_lineage(_require_str(args, "name"))

    def _tool_make_chart(self, args: dict[str, Any]) -> Any:
        kind = _require_str(args, "kind")
        if kind not in CHART_KINDS:
            raise ToolArgumentError(
                f"argument 'kind' must be one of {', '.join(CHART_KINDS)}; got {kind!r}"
            )
        columns = args.get("columns")
        if columns is not None:
            if isinstance(columns, str):
                columns = [columns]
            if not isinstance(columns, list) or not all(
                isinstance(column, str) and column for column in columns
            ):
                raise ToolArgumentError(
                    "argument 'columns' must be null, a column name, or a list of column names"
                )
        version = args.get("version")
        if version is not None and (isinstance(version, bool) or not isinstance(version, int)):
            raise ToolArgumentError("argument 'version' must be null or an integer")
        return self.tools.make_chart(
            _require_str(args, "name"), kind, columns=columns or None, version=version
        )

    def _tool_verify_report(self, args: dict[str, Any]) -> Any:
        if "claims" not in args:
            raise ToolArgumentError(
                "argument 'claims' is required (a list of claim dicts; see the tool schema)"
            )
        version = _optional_int(args, "version")
        receipts = args.get("receipts")
        if receipts is not None and not isinstance(receipts, list):
            raise ToolArgumentError("argument 'receipts' must be a list of receipt objects")
        try:
            return self.tools.verify_report(
                _require_str(args, "name"), args["claims"], version=version, receipts=receipts
            )
        except ValueError as exc:
            # unknown dataset/version etc. is an argument problem, not an internal error
            raise ToolArgumentError(str(exc)) from None

    def _tool_ml_test_score(self, args: dict[str, Any]) -> Any:
        try:
            return self.tools.ml_test_score(
                _require_str(args, "name"), version=_optional_int(args, "version")
            )
        except ValueError as exc:
            raise ToolArgumentError(str(exc)) from None

    def _tool_audit_bundle(self, args: dict[str, Any]) -> Any:
        try:
            return self.tools.audit_bundle(
                _require_str(args, "name"), version=_optional_int(args, "version")
            )
        except ValueError as exc:
            raise ToolArgumentError(str(exc)) from None

    def _tool_certify_answer(self, args: dict[str, Any]) -> Any:
        metrics = args.get("metrics")
        if not isinstance(metrics, list) or not metrics:
            raise ToolArgumentError(
                "argument 'metrics' must be a non-empty list of "
                "{metric_id, definition} objects"
            )
        note = args.get("note")
        if note is not None and not isinstance(note, str):
            raise ToolArgumentError("argument 'note' must be a string")
        try:
            return self.tools.certify_answer(
                _require_str(args, "name"),
                _require_str(args, "answer_id"),
                metrics,
                version=_optional_int(args, "version"),
                note=note,
            )
        except ToolArgumentError:
            raise
        except ValueError as exc:
            raise ToolArgumentError(str(exc)) from None

    def _tool_answer_delta(self, args: dict[str, Any]) -> Any:
        metrics = args.get("metrics")
        if metrics is not None and not isinstance(metrics, list):
            raise ToolArgumentError(
                "argument 'metrics' must be a list of {metric_id, definition} overrides"
            )
        try:
            return self.tools.answer_delta(
                _require_str(args, "name"),
                _require_str(args, "answer_id"),
                to_version=_optional_int(args, "to_version"),
                metrics=metrics,
            )
        except ValueError as exc:
            raise ToolArgumentError(str(exc)) from None


def main(argv: list[str] | None = None) -> int:
    """``python -m studio.mcp_server`` — serve stdio MCP until stdin EOF."""
    parser = argparse.ArgumentParser(
        prog="python -m studio.mcp_server",
        description="agentml studio — stdio MCP server (newline-delimited JSON-RPC 2.0)",
    )
    parser.add_argument(
        "--root",
        metavar="PATH",
        default=None,
        help=f"studio data lake root (default: ${LAKE_ROOT_ENV} or ./{DEFAULT_LAKE_ROOT})",
    )
    parser.add_argument(
        "--ingest-root",
        metavar="PATH",
        default=None,
        help=f"only files under this folder can be ingested (default: ${INGEST_ROOT_ENV} or the cwd)",
    )
    args = parser.parse_args(argv)
    StudioMCP(root=args.root, ingest_root=args.ingest_root).serve()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
