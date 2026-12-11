"""The data-science agent: an LLM driving the same tools the MCP server exposes.

The model sees exactly the MCP tool list (same schemas, same ingest-root sandbox, same
guardrails). Write tools (ingest, apply_action) are withheld unless ``allow_writes``.
Each provider runs its own native tool loop (``anthropic_agent`` / ``openai_agent``).

Wave 1 — structural citation: every MCP tool response now carries a receipt
envelope (``studio/receipts.py``), and this loop makes citation structural
rather than prompt-only. The :class:`ToolBox` records the receipt of every
tool call; after the model answers, :func:`_receipt_audit` checks each number
in the answer against the receipt-backed tool results and the loop appends a
visible receipt-audit block: the receipts on record, plus every number that
no receipt-backed result contains, marked UNVERIFIED. Per-claim attachment is
impractical in a free-text answer, so this is the documented per-response
form: the model must cite {tool, version, hash} for each number (system
prompt) and the loop flags what it cannot trace. ``verify_report`` remains
the authoritative backstop for the numbers themselves.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from studio.llm import providers
from studio.mcp_server import StudioMCP

SYSTEM_PROMPT = """You are AgentML Studio's data-science assistant. You work on datasets in the user's \
AgentML data lake through the provided tools, which run domain harnesses (leakage, split, \
fairness and data-quality gates), suggest and apply guarded preprocessing, build charts and \
verify claims.

Work like a careful senior data scientist: (1) explore_dataset first (what a row is, keys, time, \
column health, missingness, target links), then run_harness for the domain gates; (2) query_dataset for EDA - it runs SQL over table `data` and is fast on \
millions of rows, so aggregate there instead of pulling rows; (3) when asked to model, \
split_dataset (group by repeated entities, time column for out-of-time tests), then train_model \
with features the harness did not flag; (4) report test scores with their caveats.
Only name tools, action ids and parameters that list_actions or the tool list actually offer;
never invent one. If a capability is missing, say so plainly.

Ground every number and finding you state in a tool result from this conversation; if you have \
not run the tool, run it or say you have not checked. Every dataset-scoped tool response starts \
with a receipt envelope: {"receipt": {tool, dataset, version, content_hash, engine_fingerprint, \
gate_summary}}. CITE that receipt — tool, version, content hash — for every number you state. \
The loop checks your answer: any number it cannot trace to a receipt-backed tool result is \
appended to your answer marked UNVERIFIED, so cite the receipts instead of loose numbers. \
Name the gate or finding id behind each recommendation. When a gate blocks something (leakage, \
protected attributes, entity overlap), explain why in plain language and give the safe \
alternative. Keep answers short and practical: what you found, what it means for the model, \
and the next command or step."""

MAX_TOOL_RESULT_CHARS = 24_000
# Write artifacts (split manifests, model reports) but never change data: allowed by default.
_MODELLING_TOOLS = {"split_dataset", "train_model"}
FINAL_ANSWER_PROMPT = "You have used all your tool turns. Without calling any tool, give your final answer now from the results above, and say what you could not finish."

#: Numbers worth auditing: integers, thousands-separated counts, decimals,
#: with optional leading sign. The audit is a string-level backstop (see
#: _receipt_audit), not verification — verify_report stays authoritative.
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


@dataclass
class AgentResult:
    provider: str
    model: str
    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    stop_reason: str = ""
    #: Wave 1 structural citation: the receipt envelope of every tool call
    #: that carried one, in call order ({"tool", "dataset", "version",
    #: "content_hash", "engine_fingerprint", "gate_summary", "ran_at"}).
    receipts: list[dict[str, Any]] = field(default_factory=list)
    #: Numbers in the model's answer that no receipt-backed tool result
    #: contains — also appended to ``answer`` as visibly UNVERIFIED.
    unverified_claims: list[str] = field(default_factory=list)


class ToolBox:
    """MCP tool specs and an executor that never raises into the model loop."""

    def __init__(self, mcp: StudioMCP, *, allow_writes: bool = False) -> None:
        self.mcp = mcp
        self.specs = [
            spec for spec in mcp._specs
            if allow_writes or spec["name"] in _MODELLING_TOOLS
            or (spec.get("annotations") or {}).get("readOnlyHint", False)
        ]
        self.names = {spec["name"] for spec in self.specs}
        self.calls: list[dict[str, Any]] = []
        #: Full result texts (successful calls) for the post-answer audit.
        self.result_texts: list[str] = []

    def call(self, name: str, arguments: Any) -> tuple[str, bool]:
        """(result text, is_error). Records the response's receipt, if any."""
        if name not in self.names:
            text, error = f"tool {name!r} is not available (write tools need --allow-writes)", True
        else:
            try:
                result = self.mcp._tools_call({"name": name, "arguments": arguments or {}})
                text, error = result["content"][0]["text"], False
            except Exception as exc:  # tool errors go back to the model, which can correct itself
                text, error = f"{type(exc).__name__}: {exc}", True
        if len(text) > MAX_TOOL_RESULT_CHARS:
            text = text[:MAX_TOOL_RESULT_CHARS] + f"\n[truncated {len(text) - MAX_TOOL_RESULT_CHARS} chars; ask for a narrower tool call]"
        receipt: dict[str, Any] | None = None
        payload_text = text
        if not error:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict) and isinstance(parsed.get("receipt"), dict):
                receipt = parsed["receipt"]
                # the audit matches NUMBERS against the payload, not against
                # the envelope: receipt hashes are hex and would pollute the
                # string-level check with accidental digit runs
                payload_text = json.dumps(
                    {key: value for key, value in parsed.items() if key != "receipt"},
                    default=str,
                )
        self.calls.append({"tool": name, "arguments": arguments, "error": error,
                           "chars": len(text), "receipt": receipt})
        self.result_texts.append("" if error else payload_text)
        return text, error


def _receipt_citation(record: dict[str, Any]) -> str:
    receipt = record.get("receipt") or record
    return (
        f"{receipt.get('tool')} {receipt.get('dataset')} v{receipt.get('version')} "
        f"hash={receipt.get('content_hash')}"
    )


def _receipt_audit(answer: str, calls: list[dict[str, Any]], result_texts: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Structural citation check: receipts on record + numbers with no receipt backing.

    A number counts as backed when the literal (commas stripped) appears in the
    result text of a tool call that carried a receipt. String-level and
    heuristic by design — the audit makes missing provenance visible; it does
    not verify numbers (verify_report does that).
    """
    receipts: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    backed = ""
    for call, text in zip(calls, result_texts):
        receipt = call.get("receipt")
        if not receipt:
            continue
        key = (receipt.get("tool"), receipt.get("dataset"), receipt.get("version"),
               receipt.get("content_hash"))
        if key not in seen:
            seen.add(key)
            receipts.append({"tool": receipt.get("tool"), "receipt": receipt})
        backed += text.replace(",", "")
    unverified: list[str] = []
    for raw in _NUMBER_RE.findall(answer):
        if raw not in unverified and raw.replace(",", "") not in backed:
            unverified.append(raw)
    return receipts, unverified


def _audit_block(receipts: list[dict[str, Any]], unverified: list[str]) -> str:
    lines = ["", "---", "Receipt audit (structural, appended by the agent loop):"]
    if receipts:
        citations = ", ".join(
            f"{_receipt_citation(record)}" for record in receipts[:5]
        ) + (f" (+{len(receipts) - 5} more)" if len(receipts) > 5 else "")
        lines.append(f"- receipts on record: {citations}")
    if unverified:
        lines.append(
            "- UNVERIFIED numbers (no receipt-backed tool result contains them; "
            f"treat as unverified or restate from a receipted tool): {', '.join(unverified)}"
        )
    return "\n".join(lines)


def run_agent(
    question: str,
    *,
    mcp: StudioMCP,
    provider: str | None = None,
    model: str | None = None,
    allow_writes: bool = False,
    max_turns: int = 20,
    on_tool: Callable[[str, Any], None] | None = None,
) -> AgentResult:
    provider, model = providers.resolve(provider, model)
    toolbox = ToolBox(mcp, allow_writes=allow_writes)
    if on_tool is not None:
        original = toolbox.call

        def traced(name: str, arguments: Any) -> tuple[str, bool]:
            on_tool(name, arguments)
            return original(name, arguments)

        toolbox.call = traced  # type: ignore[method-assign]
    if provider == "anthropic":
        from studio.llm.anthropic_agent import run
    else:
        from studio.llm.openai_agent import run
    answer, turns, stop = run(question, provider=provider, model=model, toolbox=toolbox,
                              system=SYSTEM_PROMPT, max_turns=max_turns)
    receipts, unverified = _receipt_audit(answer, toolbox.calls, toolbox.result_texts)
    if receipts or unverified:
        answer = answer + "\n" + _audit_block(receipts, unverified)
    return AgentResult(provider, model, answer, toolbox.calls, turns, stop,
                      receipts=receipts, unverified_claims=unverified)


def tool_arguments(raw: str | None) -> dict[str, Any]:
    """Parse a model's JSON tool arguments; invalid JSON becomes an error the model sees."""
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must be a JSON object")
    return parsed
