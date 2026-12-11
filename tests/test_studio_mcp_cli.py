"""Tests for studio/mcp_server.py + studio/cli.py (agent: studio-mcp-cli).

MCP tests drive the server as a real subprocess over piped stdio (newline-
delimited JSON-RPC 2.0): initialize -> notifications/initialized -> tools/list
-> a full happy-path tool tour (ingest_file on a tmp CSV, suggest, apply,
lineage, harness, dictionary, chart, verify) -> protocol abuse (bad JSON, bad
methods, bad tools) -> the server must survive all of it and exit 0 on EOF.

CLI tests call ``cli.main([...])`` in-process against tmp_path lakes: ingest /
ls / dict / harness / prep / lineage / chart / verify, --json output parsing,
and the 0/1 exit-code contract.

The fixture is the same 42-row flawed BANKING dataset as
tests/test_studio_executor.py (group key + '?' sentinels + a perfect-predictor
leakage column + binary target + 2 exact duplicates), also written to a CSV
file for the ingest paths. All offline, no network, small rows.
"""
from __future__ import annotations

import contextlib
import csv
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from studio import cli

REPO_ROOT = Path(__file__).resolve().parents[1]

MCP_TOOL_NAMES = {
    "ping",
    "list_datasets",
    "ingest_file",
    "ingest_url",
    "get_dictionary",
    "run_harness",
    "list_actions",
    "suggest_actions",
    "apply_action",
    "get_lineage",
    "make_chart",
    "verify_report",
    "query_dataset",
    "split_dataset",
    "train_model",
    "explore_dataset",
    "compare_versions",
    # Wave 1: receipts batch
    "ml_test_score",
    "audit_bundle",
    # Wave 2: evals batch (deliberate pin update: receipts/evals family grows)
    "certify_answer",
    "answer_delta",
}


# ---------------------------------------------------------------------------
# fixtures (mirrors tests/test_studio_executor.py's flawed banking dataset)
# ---------------------------------------------------------------------------


def _flawed_rows() -> list[dict]:
    rows: list[dict] = []
    for i in range(40):
        rows.append(
            {
                "group_id": f"G{i % 5 + 1}",
                "loan_amnt": 5000 + 250 * i,
                "int_rate": 5.1 + 0.7 * i,
                "credit_score": "?" if i % 5 in (2, 3) else 600 + 12 * i,
                "recoveries": (900 + 40 * i) if i % 4 == 0 else 0.0,
                "default": 1 if i % 4 == 0 else 0,
            }
        )
    rows.append(dict(rows[2]))  # exact duplicate rows -> duplicate-row finding
    rows.append(dict(rows[3]))
    return rows


def _write_flawed_csv(directory: Path, filename: str = "flawed.csv") -> Path:
    path = directory / filename
    fieldnames = ["group_id", "loan_amnt", "int_rate", "credit_score", "recoveries", "default"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in _flawed_rows():
            writer.writerow(row)
    return path


# ---------------------------------------------------------------------------
# MCP client plumbing
# ---------------------------------------------------------------------------


class McpClient:
    """Line-oriented JSON-RPC client over a subprocess pipe."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc

    def send_raw(self, text: str) -> None:
        assert self.proc.poll() is None, "server process already exited"
        assert self.proc.stdin is not None
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()

    def send(self, message: dict[str, Any]) -> None:
        self.send_raw(json.dumps(message))

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)  # no "id": a notification expects no response

    def receive(self, timeout: float = 60.0) -> dict[str, Any]:
        holder: dict[str, Any] = {}

        def _reader() -> None:
            assert self.proc.stdout is not None
            holder["line"] = self.proc.stdout.readline()

        thread = threading.Thread(target=_reader, daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            self.proc.kill()
            raise AssertionError(f"MCP server did not respond within {timeout}s")
        line = holder.get("line")
        if not line:
            self.proc.kill()
            self.proc.wait(timeout=10)
            stderr = ""
            if self.proc.stderr is not None:
                stderr = self.proc.stderr.read()
            raise AssertionError(f"MCP server closed stdout unexpectedly; stderr: {stderr}")
        return json.loads(line)

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        id: Any = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {"jsonrpc": "2.0", "id": id, "method": method}
        if params is not None:
            request["params"] = params
        self.send(request)
        return self.receive()

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        response = self.request(
            "tools/call",
            {"name": name, "arguments": arguments if arguments is not None else {}},
        )
        assert "error" not in response, f"tools/call {name} failed: {response.get('error')}"
        content = response["result"]["content"]
        assert content and content[0]["type"] == "text"
        return json.loads(content[0]["text"])

    def close(self, timeout: float = 30.0) -> int:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        return self.proc.wait(timeout=timeout)


@contextlib.contextmanager
def _server(argv: list[str]):
    proc = subprocess.Popen(
        [sys.executable, *argv],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=str(REPO_ROOT),
    )
    client = McpClient(proc)
    try:
        yield client
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


def _studio_server(root: Path):
    return _server(
        ["-m", "studio.mcp_server", "--root", str(root / "lake"), "--ingest-root", str(root)]
    )


# ---------------------------------------------------------------------------
# MCP over stdio: full session (happy path + abuse + EOF)
# ---------------------------------------------------------------------------


def test_mcp_stdio_full_session(tmp_path: Path) -> None:
    csv_path = _write_flawed_csv(tmp_path)

    with _studio_server(tmp_path) as mcp:
        # -- initialize (echo the client's protocolVersion)
        response = mcp.request("initialize", {"protocolVersion": "2025-06-18"}, id=1)
        assert response["id"] == 1
        assert response["result"]["protocolVersion"] == "2025-06-18"
        assert response["result"]["capabilities"] == {"tools": {}}
        assert response["result"]["serverInfo"] == {
            "name": "agentml-studio",
            "version": "0.1.0",
        }

        # -- notifications/initialized: accepted silently (the NEXT request's
        #    response id proves no response was emitted for the notification)
        mcp.notify("notifications/initialized")
        response = mcp.request("ping", id=2)
        assert response["id"] == 2

        # -- tools/list: all 12 tools with inputSchema + description
        response = mcp.request("tools/list", id=3)
        tools = response["result"]["tools"]
        assert {tool["name"] for tool in tools} == MCP_TOOL_NAMES
        for tool in tools:
            assert isinstance(tool["description"], str) and tool["description"]
            schema = tool["inputSchema"]
            assert isinstance(schema, dict) and schema.get("type") == "object"
            assert isinstance(schema.get("properties"), dict)
            assert isinstance(schema.get("required"), list)

        # -- ping tool
        assert mcp.call_tool("ping") == {"pong": True}

        # -- empty lake, then ingest_file on the tmp CSV
        assert mcp.call_tool("list_datasets") == []
        handle = mcp.call_tool(
            "ingest_file", {"name": "flawed", "path": str(csv_path)}
        )
        assert handle["name"] == "flawed"
        assert handle["row_count"] == 42
        assert handle["column_count"] == 6
        assert handle["latest_version"] == 1
        assert handle["industry"] == "banking"
        pointer = handle["dictionary_pointer"]
        assert "credit_score" in pointer["columns"] and "default" in pointer["columns"]
        assert "get_dictionary" in pointer["via"]

        listed = mcp.call_tool("list_datasets")
        assert [item["name"] for item in listed] == ["flawed"]

        # -- suggest_actions (harness-driven); Wave 1: list tools arrive
        #    wrapped as {"receipt": ..., "items": [...]} — one envelope per
        #    response, never per row
        suggestions = mcp.call_tool("suggest_actions", {"name": "flawed"})
        assert suggestions["receipt"]["dataset"] == "flawed"
        suggestions = suggestions["items"]
        assert suggestions, "expected harness-driven suggestions for the flawed dataset"
        sentinel = next(s for s in suggestions if s["action_id"] == "sentinel_to_null")
        assert sentinel["params"] == {"sentinals": ["?"], "columns": ["credit_score"]}
        assert "core_stat_sentinel_string_columns" in sentinel["reason"]
        assert any(s["action_id"] == "drop_leakage_columns" for s in suggestions)

        # -- apply_action sentinel_to_null -> full ActionResult fields
        result = mcp.call_tool(
            "apply_action",
            {
                "name": "flawed",
                "action_id": "sentinel_to_null",
                "params": {"sentinals": ["?"], "columns": ["credit_score"]},
            },
        )
        for field in (
            "dataset",
            "action_id",
            "params",
            "rows_before",
            "rows_after",
            "emitted_code",
            "gate_diff",
            "findings_diff",
            "blocked",
            "blocked_reason",
            "lineage_id",
            "new_version",
            "notes",
        ):
            assert field in result, f"ActionResult field {field!r} missing from {sorted(result)}"
        assert result["dataset"] == "flawed"
        assert result["action_id"] == "sentinel_to_null"
        assert result["blocked"] is False
        assert result["new_version"] == 2
        assert result["rows_before"] == 42 and result["rows_after"] == 42
        assert result["lineage_id"]
        assert {
            "finding_id": "core_stat_sentinel_string_columns",
            "severity": "warning",
            "change": "removed",
        } in result["findings_diff"]

        # -- get_lineage sees the applied step (Wave 1: wrapped with the receipt)
        lineage = mcp.call_tool("get_lineage", {"name": "flawed"})
        assert lineage["receipt"]["dataset"] == "flawed"
        lineage = lineage["items"]
        assert len(lineage) == 1
        assert lineage[0]["action_id"] == "sentinel_to_null"
        assert lineage[0]["blocked"] is False

        # -- run_harness -> trimmed summary
        summary = mcp.call_tool("run_harness", {"name": "flawed"})
        assert summary["dataset"] == "flawed"
        assert summary["version"] == 2
        assert summary["industry"] == "banking"
        assert summary["gates_total"] >= 1
        failing_ids = {gate["gate_id"] for gate in summary["gate_failures"]}
        assert "BNK-GATE-01" in failing_ids  # recoveries leakage blocker still failing
        finding_ids = {finding["finding_id"] for finding in summary["findings"]}
        assert "core_stat_target_leakage_auroc" in finding_ids
        for finding in summary["findings"]:
            evidence = {"affected_columns", "recommended_action"} if finding["severity"] == "critical" else set()
            assert set(finding) == {"finding_id", "severity", "title"} | evidence
        assert isinstance(summary["agent_checklist_count"], int)
        assert summary["agent_checklist_count"] >= 1

        # -- get_dictionary (v2: '?' sentinels are nulls now)
        dictionary = mcp.call_tool("get_dictionary", {"name": "flawed"})
        assert dictionary["dataset"] == "flawed"
        assert dictionary["industry"] == "banking"
        names = [entry["name"] for entry in dictionary["columns"]]
        assert names == ["group_id", "loan_amnt", "int_rate", "credit_score", "recoveries", "default"]

        # -- list_actions
        specs = mcp.call_tool("list_actions")
        action_ids = {spec["action_id"] for spec in specs}
        assert {"sentinel_to_null", "drop_leakage_columns", "dedupe_rows"} <= action_ids
        assert all("params_schema" in spec and "category" in spec for spec in specs)

        # -- make_chart (explicit columns + auto-pick kind)
        histogram = mcp.call_tool(
            "make_chart", {"name": "flawed", "kind": "histogram", "columns": ["loan_amnt"]}
        )
        assert "vega-lite" in histogram["$schema"]
        assert histogram["data"]["values"]
        missingness = mcp.call_tool("make_chart", {"name": "flawed", "kind": "missingness"})
        assert {entry["column"] for entry in missingness["data"]["values"]} >= {
            "group_id",
            "credit_score",
            "default",
        }

        # -- verify_report: truthful + false + leakage claims (POST /verify semantics)
        verified = mcp.call_tool(
            "verify_report",
            {
                "name": "flawed",
                "claims": [
                    {"name": "row_count", "value": 42},
                    {"name": "row_count", "value": 999},
                    {"claim_type": "leakage_columns_avoided", "columns": ["recoveries"]},
                ],
            },
        )
        assert verified["dataset_name"] == "flawed"
        assert verified["industry"] == "banking"
        metric_statuses = {
            claim["status"]
            for claim in verified["claims"]
            if claim["claim_type"] == "declared_metric:row_count"
        }
        assert metric_statuses == {"verified", "rejected"}
        leakage_claim = next(
            claim
            for claim in verified["claims"]
            if claim["claim_type"] == "leakage_columns_avoided"
        )
        assert leakage_claim["status"] == "verified"
        assert leakage_claim["evidence"]["harness_matched_columns"] == ["recoveries"]
        assert verified["summary"]["verified"] >= 2 and verified["summary"]["rejected"] >= 1

        # -- protocol abuse: every response is an error, the loop keeps going
        mcp.send_raw("{not json at all")
        assert mcp.receive()["error"]["code"] == -32700

        response = mcp.request("no/such/method", id="err-1")
        assert response["id"] == "err-1"
        assert response["error"]["code"] == -32601

        response = mcp.request("tools/call", {"name": "no_such_tool"}, id="err-2")
        assert response["error"]["code"] == -32602

        response = mcp.request("tools/call", {"name": "get_dictionary"}, id="err-3")
        assert response["error"]["code"] == -32602  # missing required 'name'

        response = mcp.request(
            "tools/call",
            {"name": "apply_action", "arguments": {"name": "ghost", "action_id": "dedupe_rows"}},
            id="err-4",
        )
        assert response["error"]["code"] == -32603  # runtime error: unregistered dataset

        # -- the server survived everything and still serves requests
        assert mcp.proc.poll() is None
        assert mcp.call_tool("ping") == {"pong": True}
        assert mcp.proc.poll() is None

        # -- stdin EOF: clean exit 0
        assert mcp.close() == 0


def test_mcp_initialize_defaults_protocol_version_echo(tmp_path: Path) -> None:
    with _studio_server(tmp_path) as mcp:
        response = mcp.request("initialize", {"protocolVersion": "2024-11-05"})
        assert response["result"]["protocolVersion"] == "2024-11-05"
        assert response["result"]["serverInfo"]["name"] == "agentml-studio"

        response = mcp.request("initialize", {})  # no protocolVersion -> server default
        assert response["result"]["protocolVersion"] == "2025-06-18"

        response = mcp.request("ping")  # protocol-level ping -> empty result
        assert response["result"] == {}

        # unknown NOTIFICATIONS are ignored silently (never -32601, no response)
        mcp.notify("notifications/unknown")
        mcp.notify("notifications/initialized")
        response = mcp.request("tools/list", id=77)
        assert response["id"] == 77
        assert {tool["name"] for tool in response["result"]["tools"]} == MCP_TOOL_NAMES

        assert mcp.close() == 0


def test_cli_mcp_subcommand_launches_stdio_server(tmp_path: Path) -> None:
    with _server(["-m", "studio.cli", "mcp", "--root", str(tmp_path / "lake")]) as mcp:
        response = mcp.request("initialize", {"protocolVersion": "2025-06-18"})
        assert response["result"]["serverInfo"]["name"] == "agentml-studio"
        response = mcp.request(
            "tools/call", {"name": "ping", "arguments": {}}
        )
        assert json.loads(response["result"]["content"][0]["text"]) == {"pong": True}
        assert mcp.close() == 0


# ---------------------------------------------------------------------------
# CLI (in-process: cli.main([...]) -> exit code, capsys output)
# ---------------------------------------------------------------------------


@pytest.fixture()
def lake_root(tmp_path: Path) -> Path:
    return tmp_path / "lake"


@pytest.fixture()
def flawed_csv(tmp_path: Path) -> Path:
    return _write_flawed_csv(tmp_path)


def _ingest_flawed(lake_root: Path, flawed_csv: Path, capsys) -> None:
    rc = cli.main(
        ["ingest", "--name", "flawed", "--file", str(flawed_csv), "--root", str(lake_root)]
    )
    assert rc == 0
    capsys.readouterr()


def test_cli_global_root_and_json_reach_subcommands(lake_root: Path, flawed_csv: Path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(flawed_csv.parent)
    assert cli.main(["--root", str(lake_root), "ingest", "--name", "flawed", "--file", str(flawed_csv)]) == 0
    capsys.readouterr()
    assert (lake_root / "lake.sqlite").exists()
    assert not (flawed_csv.parent / "datalake").exists()
    assert cli.main(["--json", "--root", str(lake_root), "ls"]) == 0
    assert [handle["name"] for handle in json.loads(capsys.readouterr().out)] == ["flawed"]


def test_cli_ingest_ls_dict(lake_root: Path, flawed_csv: Path, capsys) -> None:
    rc = cli.main(
        ["ingest", "--name", "flawed", "--file", str(flawed_csv), "--root", str(lake_root)]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "ingested" in out and "flawed" in out and "banking" in out
    assert "rows" in out and "42" in out

    rc = cli.main(["ls", "--root", str(lake_root)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "flawed" in out and "42" in out and "banking" in out

    rc = cli.main(["ls", "--json", "--root", str(lake_root)])
    assert rc == 0
    handles = json.loads(capsys.readouterr().out)
    assert [handle["name"] for handle in handles] == ["flawed"]
    assert handles[0]["row_count"] == 42
    assert handles[0]["industry"] == "banking"

    rc = cli.main(["dict", "flawed", "--root", str(lake_root)])
    assert rc == 0
    out = capsys.readouterr().out
    for column in ("group_id", "loan_amnt", "credit_score", "recoveries", "default"):
        assert column in out

    rc = cli.main(["dict", "flawed", "--json", "--root", str(lake_root)])
    assert rc == 0
    dictionary = json.loads(capsys.readouterr().out)
    assert dictionary["dataset"] == "flawed"
    assert [entry["name"] for entry in dictionary["columns"]] == [
        "group_id",
        "loan_amnt",
        "int_rate",
        "credit_score",
        "recoveries",
        "default",
    ]


def test_cli_ingest_rows_json(lake_root: Path, tmp_path: Path, capsys) -> None:
    rows_path = tmp_path / "rows.json"
    rows_path.write_text(json.dumps(_flawed_rows()[:12]), encoding="utf-8")

    rc = cli.main(
        ["ingest", "--name", "small", "--rows-json", str(rows_path), "--root", str(lake_root)]
    )
    assert rc == 0
    capsys.readouterr()
    rc = cli.main(["ls", "--json", "--root", str(lake_root)])
    assert rc == 0
    handles = json.loads(capsys.readouterr().out)
    assert [handle["name"] for handle in handles] == ["small"]
    assert handles[0]["row_count"] == 12

    # --max-rows caps a rows-json ingest
    rc = cli.main(
        [
            "ingest",
            "--name",
            "capped",
            "--rows-json",
            str(rows_path),
            "--max-rows",
            "5",
            "--root",
            str(lake_root),
        ]
    )
    assert rc == 0
    capsys.readouterr()
    rc = cli.main(["ls", "--json", "--root", str(lake_root)])
    handles = json.loads(capsys.readouterr().out)
    assert {handle["name"]: handle["row_count"] for handle in handles}["capped"] == 5


def test_cli_harness(lake_root: Path, flawed_csv: Path, capsys) -> None:
    _ingest_flawed(lake_root, flawed_csv, capsys)

    rc = cli.main(["harness", "flawed", "--json", "--root", str(lake_root)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["dataset"] == "flawed"
    assert summary["industry"] == "banking"
    assert "BNK-GATE-01" in {gate["gate_id"] for gate in summary["gate_failures"]}
    assert "core_stat_target_leakage_auroc" in {
        finding["finding_id"] for finding in summary["findings"]
    }
    assert summary["agent_checklist_count"] >= 1

    rc = cli.main(["harness", "flawed", "--root", str(lake_root)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "industry=banking" in out and "BNK-GATE-01" in out

    rc = cli.main(["harness", "flawed", "--refresh", "--root", str(lake_root)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "industry=banking" in out and "cached=False" in out


def test_cli_prep_list_actions(lake_root: Path, capsys) -> None:
    rc = cli.main(["prep", "list-actions", "--root", str(lake_root)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "sentinel_to_null" in out and "drop_leakage_columns" in out

    rc = cli.main(["prep", "list-actions", "--json", "--root", str(lake_root)])
    assert rc == 0
    specs = json.loads(capsys.readouterr().out)
    assert {"sentinel_to_null", "dedupe_rows", "quarantine_pii"} <= {
        spec["action_id"] for spec in specs
    }
    assert all(spec["params_schema"] is not None for spec in specs)


def test_cli_prep_suggest(lake_root: Path, flawed_csv: Path, capsys) -> None:
    _ingest_flawed(lake_root, flawed_csv, capsys)

    rc = cli.main(["prep", "suggest", "flawed", "--root", str(lake_root)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "sentinel_to_null" in out
    assert "core_stat_sentinel_string_columns" in out

    rc = cli.main(["prep", "suggest", "flawed", "--limit", "2", "--json", "--root", str(lake_root)])
    assert rc == 0
    suggestions = json.loads(capsys.readouterr().out)
    assert 1 <= len(suggestions) <= 2
    assert all({"action_id", "params", "reason"} <= set(s) for s in suggestions)


def test_cli_prep_apply_leakage_drop_resolves_gate(lake_root: Path, flawed_csv: Path, capsys) -> None:
    _ingest_flawed(lake_root, flawed_csv, capsys)

    rc = cli.main(
        [
            "prep",
            "apply",
            "flawed",
            "drop_leakage_columns",
            "--params",
            '{"columns": ["recoveries"]}',
            "--root",
            str(lake_root),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "applied drop_leakage_columns on flawed" in out
    assert "saved version 2" in out
    assert "resolved gate(s): BNK-GATE-01" in out  # the gate-resolution note
    assert "core_stat_target_leakage_auroc" in out  # findings diff line

    # the stored v2 really lost the leakage column
    rc = cli.main(["dict", "flawed", "--json", "--root", str(lake_root)])
    assert rc == 0
    names = {entry["name"] for entry in json.loads(capsys.readouterr().out)["columns"]}
    assert "recoveries" not in names and "default" in names

    # --json variant returns the full ActionResult
    rc = cli.main(
        [
            "prep",
            "apply",
            "flawed",
            "dedupe_rows",
            "--params",
            '{"keep": "first"}',
            "--json",
            "--root",
            str(lake_root),
        ]
    )
    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["action_id"] == "dedupe_rows"
    assert result["blocked"] is False
    assert result["new_version"] == 3
    assert result["rows_before"] == 42 and result["rows_after"] == 40


def test_cli_prep_apply_blocked_and_force(lake_root: Path, flawed_csv: Path, capsys) -> None:
    _ingest_flawed(lake_root, flawed_csv, capsys)

    # B2: dropping the resolved target is BLOCKED, but the CLI still exits 0
    # (a block is a recorded outcome, not a command failure)
    rc = cli.main(
        [
            "prep",
            "apply",
            "flawed",
            "drop_columns",
            "--params",
            '{"columns": ["default"]}',
            "--root",
            str(lake_root),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "BLOCKED drop_columns on flawed" in out
    assert "B2" in out and "default" in out

    # --force overrides the block and saves the version
    rc = cli.main(
        [
            "prep",
            "apply",
            "flawed",
            "drop_columns",
            "--params",
            '{"columns": ["default"]}',
            "--force",
            "--root",
            str(lake_root),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "applied drop_columns on flawed" in out
    assert "forced" in out
    assert "saved version 2" in out


def test_cli_lineage(lake_root: Path, flawed_csv: Path, capsys) -> None:
    _ingest_flawed(lake_root, flawed_csv, capsys)

    rc = cli.main(["lineage", "flawed", "--root", str(lake_root)])
    assert rc == 0
    assert "no lineage recorded" in capsys.readouterr().out

    rc = cli.main(
        [
            "prep",
            "apply",
            "flawed",
            "sentinel_to_null",
            "--params",
            '{"sentinals": ["?"], "columns": ["credit_score"]}',
            "--root",
            str(lake_root),
        ]
    )
    assert rc == 0
    capsys.readouterr()

    rc = cli.main(["lineage", "flawed", "--root", str(lake_root)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "sentinel_to_null" in out and "42->42" in out

    rc = cli.main(["lineage", "flawed", "--json", "--root", str(lake_root)])
    assert rc == 0
    entries = json.loads(capsys.readouterr().out)
    assert len(entries) == 1
    assert entries[0]["action_id"] == "sentinel_to_null"
    assert entries[0]["blocked"] is False
    assert {
        "finding_id": "core_stat_sentinel_string_columns",
        "severity": "warning",
        "change": "removed",
    } in entries[0]["findings_diff"]


def test_cli_verify(lake_root: Path, flawed_csv: Path, capsys) -> None:
    _ingest_flawed(lake_root, flawed_csv, capsys)

    rc = cli.main(
        ["verify", "flawed", "--claims", '[{"name": "row_count", "value": 42}]', "--root", str(lake_root)]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[VERIFIED] declared_metric:row_count" in out

    rc = cli.main(
        ["verify", "flawed", "--claims", '[{"name": "row_count", "value": 999}]', "--root", str(lake_root)]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[REJECTED] declared_metric:row_count" in out

    rc = cli.main(
        [
            "verify",
            "flawed",
            "--claims",
            '[{"name": "row_count", "value": 42}, {"claim_type": "assumption", "text": "n=42 sample"}]',
            "--json",
            "--root",
            str(lake_root),
        ]
    )
    assert rc == 0
    response = json.loads(capsys.readouterr().out)
    assert response["dataset_name"] == "flawed"
    statuses = {
        claim["claim_type"]: claim["status"] for claim in response["claims"]
    }
    assert statuses["declared_metric:row_count"] == "verified"
    assert statuses["assumptions_made"] == "unverifiable"
    assert response["summary"]["verified"] >= 1


def test_cli_chart(lake_root: Path, flawed_csv: Path, capsys) -> None:
    _ingest_flawed(lake_root, flawed_csv, capsys)

    rc = cli.main(
        ["chart", "flawed", "histogram", "--columns", "loan_amnt", "--root", str(lake_root)]
    )
    assert rc == 0
    spec = json.loads(capsys.readouterr().out)
    assert "vega-lite" in spec["$schema"]
    assert spec["data"]["values"]

    rc = cli.main(
        [
            "chart",
            "flawed",
            "histogram",
            "--columns",
            "loan_amnt",
            "--json",
            "--root",
            str(lake_root),
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["mark"]["type"] == "bar"

    html_path = lake_root.parent / "flawed_histogram.html"
    rc = cli.main(
        [
            "chart",
            "flawed",
            "histogram",
            "--columns",
            "loan_amnt",
            "--html",
            str(html_path),
            "--root",
            str(lake_root),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["mark"]["type"] == "bar"  # stdout stays parseable
    assert html_path.is_file() and "vega" in html_path.read_text(encoding="utf-8")

    rc = cli.main(
        ["chart", "flawed", "histogram", "--ascii", "loan_amnt", "--root", str(lake_root)]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "flawed.loan_amnt" in out and "min" in out


def test_cli_error_handling(lake_root: Path, flawed_csv: Path, capsys) -> None:
    # unknown dataset -> friendly message + exit 1
    rc = cli.main(["dict", "ghost", "--root", str(lake_root)])
    assert rc == 1
    captured = capsys.readouterr()
    assert "not registered" in captured.err

    # unparseable --params JSON -> exit 1
    rc = cli.main(
        [
            "prep",
            "apply",
            "flawed",
            "dedupe_rows",
            "--params",
            "not json",
            "--root",
            str(lake_root),
        ]
    )
    assert rc == 1
    assert "--params" in capsys.readouterr().err

    # unknown subcommand / no subcommand -> exit 1 (argparse handled)
    assert cli.main(["bogus"]) == 1
    assert cli.main([]) == 1
    capsys.readouterr()

    # missing ingest file -> exit 1
    rc = cli.main(
        ["ingest", "--name", "x", "--file", str(lake_root / "nope.csv"), "--root", str(lake_root)]
    )
    assert rc == 1
    assert "error" in capsys.readouterr().err

    # unknown chart kind -> exit 1 (clear ValueError from the charts layer)
    _ingest_flawed(lake_root, flawed_csv, capsys)
    rc = cli.main(["chart", "flawed", "nope_kind", "--root", str(lake_root)])
    assert rc == 1
    assert "unknown chart kind" in capsys.readouterr().err

    # a failed command never leaves a stale exit path: the CLI still works
    rc = cli.main(["ls", "--root", str(lake_root)])
    assert rc == 0
    assert "flawed" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Round 7 P0.1: `force` is operator-only; every tool carries annotations
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _studio_server_with_env(root: Path, extra_env: dict[str, str]):
    env = {k: v for k, v in os.environ.items()}
    env.update(extra_env)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "studio.mcp_server",
            "--root",
            str(root / "lake"),
            "--ingest-root",
            str(root),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=str(REPO_ROOT),
        env=env,
    )
    client = McpClient(proc)
    try:
        yield client
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


def _call_tool(mcp, name: str, args: dict[str, Any], msg_id: int) -> dict[str, Any]:
    return mcp.request(
        "tools/call", {"name": name, "arguments": args}, id=msg_id
    )


def test_mcp_force_is_operator_only(tmp_path: Path) -> None:
    """Round 7 P0.1: no model-settable `force`; annotations on all tools."""
    import os as _os

    csv_path = _write_flawed_csv(tmp_path)

    # 1) without the operator env var: model-sent force is REJECTED
    with _studio_server_with_env(tmp_path, {}) as mcp:
        mcp.request("initialize", {"protocolVersion": "2025-06-18"}, id=1)
        mcp.notify("notifications/initialized")
        resp = _call_tool(
            mcp,
            "ingest_file",
            {"name": "flawed", "path": str(csv_path)},
            2,
        )
        assert resp["result"]["content"][0]["text"].startswith("{")
        # the block-triggering action: drop the resolved target
        resp = _call_tool(
            mcp,
            "apply_action",
            {
                "name": "flawed",
                "action_id": "drop_columns",
                "params": {"columns": ["default"]},
                "force": True,
            },
            3,
        )
        # rejected server-side: JSON-RPC error envelope (invalid params)
        assert "result" not in resp, resp
        err = resp["error"]
        assert err["code"] == -32602, err
        assert "operator-only" in err["message"], err
        assert "AGENTML_ALLOW_FORCE" in err["message"], err

        # tools/list: no tool advertises force; every tool has annotations
        listing = mcp.request("tools/list", {}, id=4)
        specs = listing["result"]["tools"]
        assert len(specs) == len(MCP_TOOL_NAMES)
        for spec in specs:
            assert "force" not in spec["inputSchema"]["properties"], spec["name"]
            assert spec["name"] == "ping" or "annotations" in spec, spec["name"]
        apply_spec = next(s for s in specs if s["name"] == "apply_action")
        assert apply_spec["annotations"] == {
            "readOnlyHint": False,
            "destructiveHint": True,
        }

    # 2) with the operator env var set: audited force override WORKS
    with _studio_server_with_env(
        tmp_path, {"AGENTML_ALLOW_FORCE": "1"}
    ) as mcp:
        mcp.request("initialize", {"protocolVersion": "2025-06-18"}, id=1)
        mcp.notify("notifications/initialized")
        resp = _call_tool(
            mcp,
            "apply_action",
            {
                "name": "flawed",
                "action_id": "drop_columns",
                "params": {"columns": ["default"]},
                "force": True,
            },
            2,
        )
        text = resp["result"]["content"][0]["text"]
        # the override succeeded: version saved, block recorded as forced
        assert '"blocked": false' in text, text[:400]
        assert "forced: block overridden" in text, text[:400]
        # ...and the lineage keeps the audited marker
        resp = mcp.request(
            "tools/call",
            {
                "name": "get_lineage",
                "arguments": {"name": "flawed"},
            },
            id=3,
        )
        lin_text = resp["result"]["content"][0]["text"]
        assert "overridden by force" in lin_text, lin_text[:400]
