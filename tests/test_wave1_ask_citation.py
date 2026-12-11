"""Wave 1, Item 2 — ask agent structural citation (no network; faked providers).

The agent loop makes receipt citation structural: the ToolBox records the
receipt envelope of every tool response, and after the model answers, the loop
checks every number in the answer against the receipt-backed tool results.
Receipts show in the session output; numbers with no receipt backing are
appended to the answer marked UNVERIFIED (and surfaced on AgentResult).
Documented honestly: per-claim attachment inside free text is impractical, so
this is the per-response form — the system prompt mandates citing
{tool, version, hash} per number, the loop flags what it cannot trace, and
verify_report stays the authoritative backstop.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("openai")
pytest.importorskip("anthropic")

from studio.llm import agent as agent_mod
from studio.llm import openai_agent, providers
from studio.mcp_server import StudioMCP


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv(providers.CONFIG_DIR_ENV, str(tmp_path / "cfg"))
    for env in ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(env, raising=False)


@pytest.fixture()
def mcp(tmp_path: Path) -> StudioMCP:
    server = StudioMCP(root=tmp_path / "lake", ingest_root=tmp_path)
    server.tools.lake.register_rows(
        "loans", [{"id": str(i), "amount": 1000 + i, "default": i % 2} for i in range(30)],
        target="default",
    )
    return server


def _completion(content=None, calls=None, finish="stop"):
    message = NS(content=content, tool_calls=calls)
    return NS(choices=[NS(message=message, finish_reason=finish)])


def _run_agent(mcp, monkeypatch, replies, question="how risky is loans?"):
    providers.save_credentials("cloudflare", "tok", "acc")
    sent = []

    def create(**kwargs):
        sent.append(kwargs["messages"])
        assert kwargs["max_tokens"] == 16000
        return next(replies)

    fake = NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setattr(openai_agent, "client_for", lambda provider: fake)
    return agent_mod.run_agent(question, mcp=mcp, provider="cloudflare", model="m"), sent


def _call_tool(name: str, arguments: str, call_id: str):
    return NS(id=call_id, function=NS(name=name, arguments=arguments))


# ---------------------------------------------------------------------------
# receipts show in the session output; numbers trace to receipted tools
# ---------------------------------------------------------------------------

def test_answer_with_numbers_shows_receipts(mcp, monkeypatch) -> None:
    """A session producing numbers shows the receipts in its output."""
    count_query = json.dumps({
        "name": "loans", "sql": "SELECT COUNT(*) AS n FROM data"})
    replies = iter([
        _completion(calls=[_call_tool("run_harness", '{"name": "loans"}', "c1")], finish="tool_calls"),
        _completion(calls=[_call_tool("query_dataset", count_query, "c2")], finish="tool_calls"),
        _completion(content="loans v1 holds 30 rows; all gates green (receipt cited)."),
    ])
    result, _ = _run_agent(mcp, monkeypatch, replies)

    # both tool calls recorded receipts (structural, not prompt-enforced)
    assert [call["tool"] for call in result.tool_calls] == ["run_harness", "query_dataset"]
    assert all(call["receipt"] for call in result.tool_calls)
    assert len(result.receipts) == 2
    first = result.receipts[0]
    assert first["tool"] == "run_harness"
    assert first["receipt"]["dataset"] == "loans"
    assert first["receipt"]["version"] == 1
    assert len(first["receipt"]["content_hash"]) == 12

    # the answer visibly carries the receipt audit with the citations
    assert "Receipt audit" in result.answer
    assert "run_harness loans v1" in result.answer
    assert "hash=" in result.answer
    # the numbers came from receipt-backed tool results -> nothing unverified
    assert result.unverified_claims == []
    assert "UNVERIFIED" not in result.answer


def test_unbacked_number_is_flagged_unverified(mcp, monkeypatch) -> None:
    """A claim without a backing receipt is flagged by the loop as UNVERIFIED
    (the 'churn = 4.2%' replay: a number no receipt-backed result contains)."""
    count_query = json.dumps({
        "name": "loans", "sql": "SELECT COUNT(*) AS n FROM data"})
    replies = iter([
        _completion(calls=[_call_tool("query_dataset", count_query, "c1")], finish="tool_calls"),
        _completion(content="churn is 4.2% and 12 loans defaulted this month."),
    ])
    result, _ = _run_agent(mcp, monkeypatch, replies)

    assert result.unverified_claims == ["4.2", "12"]
    assert "UNVERIFIED" in result.answer
    assert "4.2%" in result.answer  # the flag names the number visibly
    # the receipt of the one tool call still shows in the output
    assert "query_dataset loans v1" in result.answer and len(result.receipts) == 1


def test_receiptless_inventory_numbers_are_flagged(mcp, monkeypatch) -> None:
    """Numbers grounded only in receipt-less inventory tools (list_datasets)
    are flagged too: the citation doctrine wants receipted tools."""
    replies = iter([
        _completion(calls=[_call_tool("list_datasets", "{}", "c1")], finish="tool_calls"),
        _completion(content="loans has 30 rows."),
    ])
    result, _ = _run_agent(mcp, monkeypatch, replies)
    assert result.receipts == []  # list_datasets carries no envelope
    assert "30" in result.unverified_claims
    assert "UNVERIFIED" in result.answer


def test_number_free_answer_gets_no_audit_noise(mcp, monkeypatch) -> None:
    """No numbers, no receipts -> the loop appends nothing."""
    replies = iter([_completion(content="done, nothing to report.")])
    result, _ = _run_agent(mcp, monkeypatch, replies)
    assert result.answer == "done, nothing to report."
    assert result.receipts == [] and result.unverified_claims == []


def test_thousands_separated_and_decimal_numbers_are_audited(mcp, monkeypatch) -> None:
    """The auditor normalizes 1,234-style counts and matches decimals."""
    replies = iter([
        _completion(calls=[_call_tool("query_dataset", json.dumps({
            "name": "loans", "sql": "SELECT COUNT(*) AS n, AVG(amount) AS avg_amt FROM data"}), "c1")],
            finish="tool_calls"),
        _completion(content="we have 1,234 rows at risk and the average balance is 1015.5."),
    ])
    result, _ = _run_agent(mcp, monkeypatch, replies)
    # "30" from the query result backs nothing here; both narrated numbers are
    # absent from the tool result -> unverified
    assert result.unverified_claims == ["1,234", "1015.5"]
    assert result.receipts and result.receipts[0]["tool"] == "query_dataset"


def test_backed_numbers_are_not_flagged(mcp, monkeypatch) -> None:
    """Numbers that DO appear in a receipt-backed result stay unflagged."""
    stats_query = json.dumps({
        "name": "loans", "sql": "SELECT COUNT(*) AS n, AVG(amount) AS avg_amt FROM data"})
    replies = iter([
        _completion(calls=[_call_tool("query_dataset", stats_query, "c1")], finish="tool_calls"),
        _completion(content="we have 30 rows and the average amount is 1014.5."),
    ])
    result, _ = _run_agent(mcp, monkeypatch, replies)
    assert result.unverified_claims == []
    assert "UNVERIFIED" not in result.answer


# ---------------------------------------------------------------------------
# the system prompt mandate + unit checks on the audit machinery
# ---------------------------------------------------------------------------

def test_system_prompt_mandates_receipt_citation() -> None:
    assert "receipt" in agent_mod.SYSTEM_PROMPT
    assert "CITE that receipt" in agent_mod.SYSTEM_PROMPT
    assert "UNVERIFIED" in agent_mod.SYSTEM_PROMPT
    # the pre-existing mandates survive the rewrite
    assert "report test scores with their caveats" in agent_mod.SYSTEM_PROMPT
    assert "Name the gate or finding id" in agent_mod.SYSTEM_PROMPT


def test_receipt_audit_unit() -> None:
    calls = [
        {"tool": "run_harness", "receipt": {"tool": "run_harness", "dataset": "d", "version": 1,
                                            "content_hash": "abc123def456"}},
        {"tool": "list_datasets", "receipt": None},
    ]
    texts = ['{"receipt": {"version": 1}, "row_count": 42, "mean": 4.2}', "[]"]
    receipts, unverified = agent_mod._receipt_audit(
        "churn is 4.2% of 42 rows, but 7 seem odd", calls, texts
    )
    assert len(receipts) == 1
    assert unverified == ["7"]  # 4.2 and 42 are backed; 7 is not
    # deduplicated receipts
    again, _ = agent_mod._receipt_audit("x", calls + [calls[0]], texts + [texts[0]])
    assert len(again) == 1
