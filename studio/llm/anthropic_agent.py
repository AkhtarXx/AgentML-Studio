"""Claude tool loop (official Anthropic SDK, manual loop so every call is logged)."""

from __future__ import annotations

from typing import Any

from studio.llm import providers

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


def run(question: str, *, provider: str, model: str, toolbox: Any, system: str, max_turns: int) -> tuple[str, int, str]:
    import anthropic

    client = providers._anthropic_client(anthropic)
    tools = [
        {"name": spec["name"], "description": spec["description"], "input_schema": spec["inputSchema"]}
        for spec in toolbox.specs
    ]
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    extra: dict[str, Any] = {}
    if model in _FALLBACK_MODELS:
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    response = None
    for turn in range(1, max_turns + 1):
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=system,
            tools=tools,
            messages=messages,
            output_config={"effort": "high"},
            **extra,
        )
        if response.stop_reason == "refusal":
            return "The model declined this request.", turn, "refusal"
        if response.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": response.content})
            continue
        tool_uses = [block for block in response.content if block.type == "tool_use"]
        if response.stop_reason != "tool_use" or not tool_uses:
            return _text(response), turn, response.stop_reason or "end_turn"
        # Full content goes back unchanged: thinking blocks must be replayed as-is.
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in tool_uses:
            text, is_error = toolbox.call(block.name, block.input)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": text, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    # Out of turns: one tool-free call so the work done so far becomes an answer, not silence.
    from studio.llm.agent import FINAL_ANSWER_PROMPT

    # Every tool_use already has its result; tools stay declared but tool_choice none forbids new calls.
    messages.append({"role": "user", "content": FINAL_ANSWER_PROMPT})
    final = client.beta.messages.create(model=model, max_tokens=16000, system=system, tools=tools,
                                        tool_choice={"type": "none"}, messages=messages,
                                        output_config={"effort": "high"}, **extra)
    return _text(final), max_turns + 1, "max_turns"


def _text(response: Any) -> str:
    return "\n".join(block.text for block in response.content if block.type == "text").strip()
