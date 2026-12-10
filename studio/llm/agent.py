"""The data-science agent: an LLM driving the same tools the MCP server exposes.

The model sees exactly the MCP tool list (same schemas, same ingest-root sandbox, same
guardrails). Write tools (ingest, apply_action) are withheld unless ``allow_writes``.
Each provider runs its own native tool loop (``anthropic_agent`` / ``openai_agent``).
"""

from __future__ import annotations

import json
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
not run the tool, run it or say you have not checked. Name the gate or finding id behind each \
recommendation. When a gate blocks something (leakage, protected attributes, entity overlap), \
explain why in plain language and give the safe alternative. Keep answers short and practical: \
what you found, what it means for the model, and the next command or step."""

MAX_TOOL_RESULT_CHARS = 24_000
# Write artifacts (split manifests, model reports) but never change data: allowed by default.
_MODELLING_TOOLS = {"split_dataset", "train_model"}
FINAL_ANSWER_PROMPT = "You have used all your tool turns. Without calling any tool, give your final answer now from the results above, and say what you could not finish."


@dataclass
class AgentResult:
    provider: str
    model: str
    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    stop_reason: str = ""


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

    def call(self, name: str, arguments: Any) -> tuple[str, bool]:
        """(result text, is_error)."""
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
        self.calls.append({"tool": name, "arguments": arguments, "error": error, "chars": len(text)})
        return text, error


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
    return AgentResult(provider, model, answer, toolbox.calls, turns, stop)


def tool_arguments(raw: str | None) -> dict[str, Any]:
    """Parse a model's JSON tool arguments; invalid JSON becomes an error the model sees."""
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must be a JSON object")
    return parsed
