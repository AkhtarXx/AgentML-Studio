"""Chat Completions tool loop for OpenAI and Cloudflare Workers AI (OpenAI-compatible)."""

from __future__ import annotations

import json
from typing import Any

from studio.llm import providers
from studio.llm.agent import tool_arguments


def client_for(provider: str) -> Any:
    from openai import OpenAI

    creds = providers.credentials(provider)
    if provider == "cloudflare":
        base = providers.CLOUDFLARE_API.format(account_id=creds["account_id"]) + "/ai/v1"
        return OpenAI(api_key=creds["api_key"], base_url=base)
    return OpenAI(api_key=creds["api_key"])


def run(question: str, *, provider: str, model: str, toolbox: Any, system: str, max_turns: int) -> tuple[str, int, str]:
    client = client_for(provider)
    tools = [
        {"type": "function", "function": {
            "name": spec["name"], "description": spec["description"], "parameters": spec["inputSchema"],
        }}
        for spec in toolbox.specs
    ]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    message = None
    for turn in range(1, max_turns + 1):
        # Workers AI's default output cap is tiny and reasoning models spend it all thinking.
        limit = {"max_tokens": 16000} if provider == "cloudflare" else {"max_completion_tokens": 16000}
        completion = client.chat.completions.create(model=model, messages=messages, tools=tools, **limit)
        choice = completion.choices[0]
        message = choice.message
        if not message.tool_calls:
            answer = (message.content or "").strip()
            if not answer and choice.finish_reason == "length":
                answer = "[the model hit its output limit before answering; try a larger model or a narrower question]"
            return answer, turn, choice.finish_reason or "stop"
        messages.append({
            "role": "assistant",
            "content": message.content or "",  # Workers AI rejects null content
            "tool_calls": [
                {"id": call.id, "type": "function",
                 "function": {"name": call.function.name, "arguments": call.function.arguments}}
                for call in message.tool_calls
            ],
        })
        for call in message.tool_calls:
            try:
                arguments = tool_arguments(call.function.arguments)
            except (json.JSONDecodeError, ValueError) as exc:
                text = f"invalid tool arguments ({exc}); send a JSON object matching the schema"
            else:
                text, _ = toolbox.call(call.function.name, arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
    # Out of turns: one tool-free call so the work done so far becomes an answer, not silence.
    from studio.llm.agent import FINAL_ANSWER_PROMPT

    messages.append({"role": "user", "content": FINAL_ANSWER_PROMPT})
    limit = {"max_tokens": 16000} if provider == "cloudflare" else {"max_completion_tokens": 16000}
    final = client.chat.completions.create(model=model, messages=messages, tools=tools, tool_choice="none", **limit)
    return (final.choices[0].message.content or "").strip(), max_turns + 1, "max_turns"
