"""Bring-your-own-key LLM layer: credentials, model choice, and both tool loops (no network)."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("openai")
pytest.importorskip("anthropic")

from studio.llm import agent as agent_mod
from studio.llm import anthropic_agent, openai_agent, providers
from studio.mcp_server import StudioMCP


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv(providers.CONFIG_DIR_ENV, str(tmp_path / "cfg"))
    for env in ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(env, raising=False)


@pytest.fixture()
def mcp(tmp_path):
    server = StudioMCP(root=tmp_path / "lake", ingest_root=tmp_path)
    server.tools.lake.register_rows("loans", [{"id": str(i), "amount": i, "default": i % 2} for i in range(30)])
    return server


def test_credentials_are_stored_masked_and_env_wins(tmp_path, monkeypatch) -> None:
    providers.save_credentials("openai", "sk-secret-1234")
    assert providers.credentials("openai")["api_key"] == "sk-secret-1234"
    row = next(r for r in providers.status() if r["provider"] == "openai")
    assert row["configured"] and row["key"] == "...1234"
    assert "sk-secret" not in json.dumps(providers.status())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-9999")
    assert providers.credentials("openai")["api_key"] == "sk-env-9999"
    with pytest.raises(ValueError, match="account id"):
        providers.save_credentials("cloudflare", "tok")
    assert providers.forget_credentials("openai") and not providers.forget_credentials("openai")


def test_api_keys_never_land_in_the_json_file_and_old_files_migrate(tmp_path, _in_memory_secret_store) -> None:
    providers.save_credentials("cloudflare", "cf-secret", "acc")
    assert "cf-secret" not in (providers.config_dir() / "credentials.json").read_text()
    assert providers.credentials("cloudflare") == {"account_id": "acc", "api_key": "cf-secret"}
    providers._write("credentials.json", {"openai": {"api_key": "sk-old"}})  # pre-keyring install
    assert providers.credentials("openai")["api_key"] == "sk-old"
    assert "sk-old" not in (providers.config_dir() / "credentials.json").read_text()


def test_parse_cloudflare_dashboard_copy(tmp_path) -> None:
    page = tmp_path / "cf.txt"
    page.write_text("Token created successfully\nAccount ID\nacc123\nYour API Token\n\ntok456\nAccess Key ID\nx\n")
    assert providers.parse_cloudflare_dashboard_file(page) == ("acc123", "tok456")


def test_resolve_needs_credentials_and_honours_selection() -> None:
    with pytest.raises(ValueError, match="llm login"):
        providers.resolve("openai")
    providers.save_credentials("cloudflare", "tok", "acc")
    providers.select("cloudflare", "@cf/zai-org/glm-5.3")
    assert providers.resolve() == ("cloudflare", "@cf/zai-org/glm-5.3")
    assert providers.resolve("cloudflare", "other") == ("cloudflare", "other")


def test_toolbox_withholds_write_tools_and_returns_errors(mcp) -> None:
    box = agent_mod.ToolBox(mcp)
    assert "apply_action" not in box.names and "run_harness" in box.names
    text, error = box.call("apply_action", {})
    assert error and "--allow-writes" in text
    text, error = box.call("get_dictionary", {"name": "missing"})
    assert error
    assert "apply_action" in agent_mod.ToolBox(mcp, allow_writes=True).names


def _completion(content=None, calls=None, finish="stop"):
    message = NS(content=content, tool_calls=calls)
    return NS(choices=[NS(message=message, finish_reason=finish)])


def test_openai_compatible_loop_runs_tools_then_answers(mcp, monkeypatch) -> None:
    providers.save_credentials("cloudflare", "tok", "acc")
    replies = iter([
        _completion(calls=[NS(id="c1", function=NS(name="list_datasets", arguments="{}"))], finish="tool_calls"),
        _completion(calls=[NS(id="c2", function=NS(name="run_harness", arguments="not json"))], finish="tool_calls"),
        _completion(content="loans has 30 rows"),
    ])
    sent = []

    def create(**kwargs):
        sent.append(json.loads(json.dumps(kwargs["messages"], default=str)))
        assert kwargs["max_tokens"] == 16000
        return next(replies)

    fake = NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setattr(openai_agent, "client_for", lambda provider: fake)
    result = agent_mod.run_agent("how big is loans?", mcp=mcp, provider="cloudflare", model="m")
    # Wave 1 receipt audit: "30" is grounded in the list_datasets result but
    # no receipt-backed tool produced it, so the loop appends the audit and
    # marks the number unverified (the citation doctrine: numbers come from
    # receipted tools).
    assert result.answer.startswith("loans has 30 rows") and result.turns == 3
    assert "UNVERIFIED" in result.answer and "30" in result.unverified_claims
    assert result.receipts == []
    assert [c["tool"] for c in result.tool_calls] == ["list_datasets"]
    assert "receipt" in result.tool_calls[0] and result.tool_calls[0]["receipt"] is None
    tool_messages = [m for m in sent[-1] if m["role"] == "tool"]
    assert "loans" in tool_messages[0]["content"] and "invalid tool arguments" in tool_messages[1]["content"]
    assert all(m["content"] is not None for m in sent[-1])


def test_anthropic_loop_replays_content_and_reports_tool_errors(mcp, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    turns = iter([
        NS(stop_reason="tool_use", content=[NS(type="tool_use", id="t1", name="apply_action", input={})]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="done")]),
    ])
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return next(turns)

    fake = NS(beta=NS(messages=NS(create=create)))
    monkeypatch.setattr(providers, "_anthropic_client", lambda anthropic: fake)
    result = agent_mod.run_agent("go", mcp=mcp, provider="anthropic", model="claude-opus-5-5")
    assert result.answer == "done"
    assert calls[0]["fallbacks"] == "default"
    tool_result = calls[1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] and tool_result["tool_use_id"] == "t1"


def test_openai_loop_turns_its_work_into_an_answer_at_the_turn_limit(mcp, monkeypatch) -> None:
    providers.save_credentials("cloudflare", "tok", "acc")
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if kwargs.get("tool_choice") == "none":
            return _completion(content="summary of what was found")
        return _completion(calls=[NS(id=f"c{len(calls)}", function=NS(name="list_datasets", arguments="{}"))],
                           finish="tool_calls")

    monkeypatch.setattr(openai_agent, "client_for", lambda provider: NS(chat=NS(completions=NS(create=create))))
    result = agent_mod.run_agent("go", mcp=mcp, provider="cloudflare", model="m", max_turns=3)
    assert result.answer == "summary of what was found" and result.stop_reason == "max_turns"
    assert "split_dataset" in agent_mod.ToolBox(mcp).names and "apply_action" not in agent_mod.ToolBox(mcp).names
