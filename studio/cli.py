"""studio/cli.py — argparse front-end to the studio (agent: studio-mcp-cli).

Every subcommand is a thin shell over :class:`studio.mcp_server.StudioTools`
(the same 12 tool implementations the MCP server exposes), so the CLI and the
MCP surface can never drift apart. Human mode prints stdlib-formatted tables;
``--json`` prints ``json.dumps`` payloads for machines.

Exit codes: 0 success, 1 handled error (friendly message on stderr).

Subcommands::

    ingest --name N (--file PATH | --url URL | --rows-json FILE)
           [--replace] [--max-rows N]
    ls
    dict NAME
    harness NAME [--refresh]
    export NAME [--odcs OUT.yaml] [--openlineage OUT.json]
    prep list-actions
    prep suggest NAME [--limit N]
    prep apply NAME ACTION_ID --params '<json>' [--force]
    lineage NAME
    chart NAME KIND [--columns a,b] [--version N] [--html OUT] [--ascii COLUMN]
    verify NAME --claims '<json>'
    mcp                      (launch the stdio MCP server)

``--json`` and ``--root PATH`` are accepted by every subcommand (and by the
top-level parser, so both ``studio --json ls`` and ``studio ls --json`` work).
Lake root default: ``$AGENTANALYSE_LAKE_ROOT`` or ``./datalake``.

Chart command output contract: stdout is the Vega-Lite spec JSON (indent=2 in
human mode, compact with ``--json``); ``--ascii COLUMN`` replaces it with the
terminal histogram; ``--html OUT`` writes the rendered single-file HTML and
reports the path on stderr so stdout stays machine-parseable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from libs.harness_core.models import AgentHarnessPayload
from studio.charts import ascii_preview, render_html
from studio.datalake import DataLake
from studio.exporters import dump_odcs_yaml, export_odcs, export_openlineage_assertions
from studio.mcp_server import (
    DEFAULT_LAKE_ROOT,
    LAKE_ROOT_ENV,
    StudioTools,
    ToolArgumentError,
)

__all__ = ["main"]

_MAX_CELL = 64


class CliUsageError(Exception):
    """A handled CLI error (bad usage / bad input file / bad JSON argument)."""


class _Parser(argparse.ArgumentParser):
    """argparse subclass that raises instead of exiting(2) on usage errors."""

    def error(self, message: str) -> None:  # noqa: D102 - argparse hook
        raise CliUsageError(message)


# ---------------------------------------------------------------------------
# stdlib formatting helpers (no external pretty-printers)
# ---------------------------------------------------------------------------


def _print_table(headers: list[str], rows: list[list[Any]]) -> None:
    norm_rows = [[("" if cell is None else str(cell)) for cell in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in norm_rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], min(_MAX_CELL, len(cell)))

    def emit(cells: list[str]) -> None:
        parts = []
        for index, cell in enumerate(cells):
            text = cell if len(cell) <= widths[index] else cell[: widths[index] - 1] + "..."
            parts.append(text.ljust(widths[index]))
        print("  ".join(parts).rstrip())

    emit(headers)
    emit(["-" * width for width in widths])
    for row in norm_rows:
        emit(row)


def _truncate(text: Any, limit: int = 100) -> str:
    value = "" if text is None else str(text)
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _dump_json(payload: Any, compact: bool = False) -> None:
    if compact:
        print(json.dumps(payload, ensure_ascii=True, default=str))
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=True, default=str))


def _parse_json_argument(text: str | None, flag: str) -> Any:
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CliUsageError(f"{flag} is not valid JSON: {exc}") from None


def _load_rows_json(path: str) -> list[dict[str, Any]]:
    file = Path(path)
    if not file.is_file():
        raise CliUsageError(f"--rows-json file not found: {path}")
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CliUsageError(f"--rows-json file {path} is not valid JSON: {exc}") from None
    if not isinstance(data, list) or not data or not all(isinstance(row, dict) for row in data):
        raise CliUsageError(
            f"--rows-json file {path} must contain a non-empty JSON array of object rows"
        )
    return data


def _tools_for(args: argparse.Namespace) -> StudioTools:
    root = getattr(args, "root", None) or os.environ.get(LAKE_ROOT_ENV) or DEFAULT_LAKE_ROOT
    return StudioTools(DataLake(root=root))


# ---------------------------------------------------------------------------
# command handlers (each returns the process exit code)
# ---------------------------------------------------------------------------


def _print_handle(handle: dict[str, Any]) -> None:
    _print_table(
        ["field", "value"],
        [
            ["name", handle.get("name")],
            ["rows", handle.get("row_count")],
            ["columns", handle.get("column_count")],
            ["version", handle.get("latest_version")],
            ["industry", handle.get("industry")],
            ["sub_domain", handle.get("sub_domain")],
            ["storage", handle.get("storage_path")],
        ],
    )
    pointer = handle.get("dictionary_pointer")
    if isinstance(pointer, dict):
        print(
            "dictionary  "
            + _truncate(", ".join(pointer.get("columns") or []))
            + f"  (call: dict {pointer.get('dataset')} / get_dictionary)"
        )


def _cmd_ingest(args: argparse.Namespace) -> int:
    tools = _tools_for(args)
    load_kwargs: dict[str, Any] = {}
    if args.max_rows is not None:
        if args.max_rows < 1:
            raise CliUsageError("--max-rows must be >= 1")
        load_kwargs["max_rows"] = args.max_rows

    if args.file:
        handle = tools.ingest_file(
            args.name, args.file, replace=args.replace, load_kwargs=load_kwargs
        )
        source = f"file {args.file}"
    elif args.url:
        handle = tools.ingest_url(
            args.name, args.url, replace=args.replace, load_kwargs=load_kwargs
        )
        source = f"url {args.url}"
    else:
        rows = _load_rows_json(args.rows_json)
        if args.max_rows is not None:
            rows = rows[: args.max_rows]
        handle = tools.lake.register_rows(args.name, rows, replace=args.replace).model_dump()
        source = f"rows-json {args.rows_json}"

    if args.json:
        _dump_json(handle)
    else:
        print(f"ingested {handle.get('name')!r} from {source}")
        _print_handle(handle)
    return 0


def _cmd_ls(args: argparse.Namespace) -> int:
    tools = _tools_for(args)
    handles = tools.list_datasets()
    if args.json:
        _dump_json(handles)
        return 0
    if not handles:
        root = getattr(args, "root", None) or os.environ.get(LAKE_ROOT_ENV) or DEFAULT_LAKE_ROOT
        print(f"no datasets registered in lake root {str(root)!r}")
        return 0
    _print_table(
        ["name", "rows", "cols", "ver", "industry", "sub_domain"],
        [
            [
                handle.get("name"),
                handle.get("row_count"),
                handle.get("column_count"),
                handle.get("latest_version"),
                handle.get("industry") or "-",
                handle.get("sub_domain") or "-",
            ]
            for handle in handles
        ],
    )
    return 0


def _cmd_dict(args: argparse.Namespace) -> int:
    tools = _tools_for(args)
    dictionary = tools.get_dictionary(args.name)
    if args.json:
        _dump_json(dictionary)
        return 0
    print(
        f"{dictionary['dataset']} - industry={dictionary['industry']} "
        f"sub_domain={dictionary['sub_domain']} generated_at={dictionary['generated_at']}"
    )
    _print_table(
        ["column", "dtype", "tags", "null%", "unique", "samples", "domain_note"],
        [
            [
                entry["name"],
                entry["dtype"],
                ",".join(entry["semantic_tags"]) or "-",
                f"{entry['null_ratio']:.0%}",
                entry["unique_count"],
                _truncate(", ".join(str(value) for value in entry["sample_values"][:3]), 40),
                _truncate(entry["domain_note"], 60) if entry["domain_note"] else "-",
            ]
            for entry in dictionary["columns"]
        ],
    )
    return 0


def _cmd_harness(args: argparse.Namespace) -> int:
    tools = _tools_for(args)
    summary = tools.run_harness(args.name, refresh=args.refresh)
    if args.json:
        _dump_json(summary)
        return 0
    print(
        f"{summary['dataset']} v{summary['version']} - industry={summary['industry']} "
        f"sub_domain={summary['sub_domain']} confidence={summary['confidence']} "
        f"cached={summary['cached']}"
    )
    print(
        f"gates: {len(summary['gate_failures'])} failing of {summary['gates_total']} "
        f"| findings: {len(summary['findings'])} "
        f"| agent_checklist items: {summary['agent_checklist_count']}"
    )
    if summary["gate_failures"]:
        print("failing gates:")
        _print_table(
            ["gate_id", "severity", "columns", "details"],
            [
                [
                    gate["gate_id"],
                    gate["severity"],
                    ",".join(gate["affected_columns"]) or "-",
                    _truncate(gate["details"], 80),
                ]
                for gate in summary["gate_failures"]
            ],
        )
    if summary["findings"]:
        print("findings:")
        _print_table(
            ["finding_id", "severity", "title"],
            [
                [finding["finding_id"], finding["severity"], _truncate(finding["title"], 80)]
                for finding in summary["findings"]
            ],
        )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    """Round 7 (P2.1) read-only export: harness gates/results -> ODCS + OpenLineage.

    Reuses the lake's cached harness run (the same orchestrator result the
    ``harness`` command summarizes) — no re-computation, no state change.
    """
    if not args.odcs and not args.openlineage:
        raise CliUsageError("export requires --odcs OUT.yaml and/or --openlineage OUT.json")
    tools = _tools_for(args)
    result = tools.lake.run_harness(args.name)
    primary = result.get("primary_harness")
    if not primary:
        raise CliUsageError(f"no harness result for {args.name!r} — run `harness {args.name}` first")
    payload = AgentHarnessPayload.model_validate(primary)

    summary: dict[str, Any] = {
        "dataset": args.name,
        "industry": result.get("industry"),
        "gates": len(payload.quality_gates),
        "gate_results": len(payload.gate_results),
    }
    if args.odcs:
        contract = export_odcs(payload)
        schema_obj = contract["schema"][0]
        entries = list(schema_obj.get("quality") or [])
        entries += [
            entry
            for prop in schema_obj.get("properties") or []
            for entry in (prop.get("quality") or [])
        ]
        path = Path(args.odcs)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dump_odcs_yaml(contract), encoding="utf-8")
        summary["odcs"] = {
            "path": str(path),
            "quality_entries": len(entries),
            "contract_id": contract["id"],
        }
    if args.openlineage:
        facet = export_openlineage_assertions(payload)
        path = Path(args.openlineage)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(facet, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        summary["openlineage"] = {
            "path": str(path),
            "assertions": len(facet["assertions"]),
        }

    if args.json:
        _dump_json(summary)
        return 0
    print(
        f"exported {args.name!r} (industry={summary['industry']}): "
        f"{summary['gates']} quality gate(s), {summary['gate_results']} gate result(s)"
    )
    if "odcs" in summary:
        print(
            f"  ODCS v3 contract {summary['odcs']['contract_id']!r}: "
            f"{summary['odcs']['quality_entries']} quality entries -> {summary['odcs']['path']}"
        )
    if "openlineage" in summary:
        print(
            f"  OpenLineage dataQualityAssertions facet: "
            f"{summary['openlineage']['assertions']} assertions -> {summary['openlineage']['path']}"
        )
    return 0


def _cmd_prep_list_actions(args: argparse.Namespace) -> int:
    tools = _tools_for(args)
    specs = tools.list_actions()
    if args.json:
        _dump_json(specs)
        return 0
    _print_table(
        ["action_id", "category", "guarded", "title"],
        [
            [
                spec["action_id"],
                spec["category"],
                "yes" if spec["harness_guarded"] else "-",
                spec["title"],
            ]
            for spec in specs
        ],
    )
    return 0


def _cmd_prep_suggest(args: argparse.Namespace) -> int:
    tools = _tools_for(args)
    suggestions = tools.suggest_actions(args.name, limit=args.limit)
    if args.json:
        _dump_json(suggestions)
        return 0
    if not suggestions:
        print(f"no suggestions for {args.name!r} — the harness found nothing actionable")
        return 0
    for index, suggestion in enumerate(suggestions, start=1):
        action = suggestion.get("action_id") or "note"
        print(f"{index}. {action} {_truncate(json.dumps(suggestion.get('params') or {}), 70)}")
        print(f"   {_truncate(suggestion.get('reason'), 110)}")
    return 0


def _cmd_prep_apply(args: argparse.Namespace) -> int:
    tools = _tools_for(args)
    params = _parse_json_argument(args.params, "--params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise CliUsageError("--params must be a JSON object")
    result = tools.apply_action(
        args.name, args.action_id, params=params, force=args.force
    )
    if args.json:
        _dump_json(result)
        return 0
    if result["blocked"]:
        print(f"BLOCKED {result['action_id']} on {result['dataset']}: {result['blocked_reason']}")
    else:
        version = result["new_version"]
        suffix = f"saved version {version}" if version else "no new version saved"
        print(
            f"applied {result['action_id']} on {result['dataset']}: "
            f"{result['rows_before']} -> {result['rows_after']} rows ({suffix})"
        )
    for note in result["notes"]:
        print(f"note: {note}")
    for record in result["gate_diff"]:
        print(
            f"  gate {record.get('gate_id')}: "
            f"{'passing' if record.get('before_passed') else 'failing'} -> "
            f"{'passing' if record.get('after_passed') else 'failing'} "
            f"({record.get('severity')})"
        )
    for record in result["findings_diff"]:
        print(f"  finding {record.get('finding_id')}: {record.get('change')} ({record.get('severity')})")
    return 0


def _cmd_lineage(args: argparse.Namespace) -> int:
    tools = _tools_for(args)
    entries = tools.get_lineage(args.name)
    if args.json:
        _dump_json(entries)
        return 0
    if not entries:
        print(f"no lineage recorded for {args.name!r} yet")
        return 0
    _print_table(
        ["entry", "action", "rows", "columns", "blocked", "reason"],
        [
            [
                entry["entry_id"][:8],
                entry["action_id"],
                f"{entry['rows_before']}->{entry['rows_after']}",
                f"{len(entry['columns_before'])}->{len(entry['columns_after'])}",
                "yes" if entry["blocked"] else "-",
                _truncate(entry["blocked_reason"], 50) if entry["blocked_reason"] else "-",
            ]
            for entry in entries
        ],
    )
    return 0


def _cmd_chart(args: argparse.Namespace) -> int:
    tools = _tools_for(args)
    columns = None
    if args.columns:
        columns = [column.strip() for column in args.columns.split(",") if column.strip()]
    spec = tools.make_chart(args.name, args.kind, columns=columns or None, version=args.version)
    if args.html:
        rendered = render_html([spec], f"{args.name} - {args.kind}", args.html)
        print(f"rendered html -> {rendered}", file=sys.stderr)
    if args.ascii:
        print(ascii_preview(tools.lake, args.name, args.ascii))
        return 0
    _dump_json(spec, compact=bool(args.json))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    tools = _tools_for(args)
    claims = _parse_json_argument(args.claims, "--claims")
    if claims is None:
        raise CliUsageError("--claims is required (a JSON list of claims)")
    response = tools.verify_report(args.name, claims)
    if args.json:
        _dump_json(response)
        return 0
    print(f"{response['dataset_name']} - industry={response['industry']}")
    for claim in response["claims"]:
        print(
            f"[{claim['status'].upper()}] {claim['claim_type']}: {claim['claim_summary']}"
        )
    summary = response["summary"]
    print(
        f"summary: {summary.get('verified', 0)} verified, "
        f"{summary.get('rejected', 0)} rejected, {summary.get('unverifiable', 0)} unverifiable"
    )
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from studio import mcp_server

    root = getattr(args, "root", None) or os.environ.get(LAKE_ROOT_ENV) or DEFAULT_LAKE_ROOT
    return mcp_server.main(["--root", str(root)])


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        help="machine-readable JSON output (json.dumps) instead of tables",
    )
    parser.add_argument(
        "--root",
        metavar="PATH",
        default=None,
        help=f"studio data lake root (default: ${LAKE_ROOT_ENV} or ./{DEFAULT_LAKE_ROOT})",
    )


def _build_parser() -> _Parser:
    parser = _Parser(
        prog="python -m studio.cli",
        description="agentml studio - one-place data workspace (lake, guided prep, charts, verify)",
    )
    _add_common_flags(parser)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    def leaf(name: str, help_text: str) -> argparse.ArgumentParser:
        sub_parser = sub.add_parser(name, help=help_text, description=help_text)
        _add_common_flags(sub_parser)
        return sub_parser

    ingest = leaf("ingest", "register a new dataset in the lake (file / url / rows-json)")
    ingest.add_argument("--name", required=True, metavar="NAME", help="dataset name")
    source = ingest.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", metavar="PATH", help="local csv/tsv/zip file")
    source.add_argument("--url", metavar="URL", help="http(s) URL of a csv/tsv/zip file")
    source.add_argument("--rows-json", metavar="FILE", help="JSON file with a list of object rows")
    ingest.add_argument("--replace", action="store_true", help="overwrite an existing dataset")
    ingest.add_argument("--max-rows", type=int, metavar="N", default=None, help="row cap for the loader")
    ingest.set_defaults(func=_cmd_ingest)

    ls = leaf("ls", "list registered datasets")
    ls.set_defaults(func=_cmd_ls)

    dictionary = leaf("dict", "print the auto data dictionary of a dataset")
    dictionary.add_argument("name", metavar="NAME")
    dictionary.set_defaults(func=_cmd_dict)

    harness = leaf("harness", "run the industry harness on a dataset (trimmed summary)")
    harness.add_argument("name", metavar="NAME")
    harness.add_argument("--refresh", action="store_true", help="bypass the sqlite runs cache")
    harness.set_defaults(func=_cmd_harness)

    export = leaf(
        "export",
        "export harness gates/results as an ODCS v3.x contract (YAML) and/or "
        "an OpenLineage dataQualityAssertions facet (JSON)",
    )
    export.add_argument("name", metavar="NAME")
    export.add_argument(
        "--odcs",
        metavar="OUT",
        default=None,
        help="write the ODCS v3.x data contract (JSON-compatible YAML) to OUT",
    )
    export.add_argument(
        "--openlineage",
        metavar="OUT",
        default=None,
        help="write the OpenLineage dataQualityAssertions facet JSON to OUT",
    )
    export.set_defaults(func=_cmd_export)

    prep = sub.add_parser("prep", help="guided preprocessing (actions, suggestions, applies)")
    _add_common_flags(prep)
    prep_sub = prep.add_subparsers(dest="prep_command", metavar="SUBCOMMAND", required=True)

    def prep_leaf(name: str, help_text: str) -> argparse.ArgumentParser:
        sub_parser = prep_sub.add_parser(name, help=help_text, description=help_text)
        _add_common_flags(sub_parser)
        return sub_parser

    prep_actions = prep_leaf("list-actions", "list the registered preprocessing actions")
    prep_actions.set_defaults(func=_cmd_prep_list_actions)

    prep_suggest = prep_leaf("suggest", "harness-driven action suggestions for a dataset")
    prep_suggest.add_argument("name", metavar="NAME")
    prep_suggest.add_argument("--limit", type=int, metavar="N", default=10)
    prep_suggest.set_defaults(func=_cmd_prep_suggest)

    prep_apply = prep_leaf("apply", "apply one action through the guarded executor")
    prep_apply.add_argument("name", metavar="NAME")
    prep_apply.add_argument("action_id", metavar="ACTION_ID")
    prep_apply.add_argument("--params", metavar="JSON", default="{}", help="action params JSON object")
    prep_apply.add_argument("--force", action="store_true", help="override a block (audited)")
    prep_apply.set_defaults(func=_cmd_prep_apply)

    lineage = leaf("lineage", "print the transformation lineage of a dataset")
    lineage.add_argument("name", metavar="NAME")
    lineage.set_defaults(func=_cmd_lineage)

    chart = leaf("chart", "build a Vega-Lite chart for a dataset (JSON to stdout)")
    chart.add_argument("name", metavar="NAME")
    chart.add_argument("kind", metavar="KIND", help="histogram|bar|time_series|scatter|box|correlation|missingness|profile_dashboard")
    chart.add_argument("--columns", metavar="A,B", default=None, help="comma-separated columns (default: auto)")
    chart.add_argument("--version", type=int, metavar="N", default=None, help="dataset version (default: latest)")
    chart.add_argument("--html", metavar="OUT", default=None, help="also render a single-file HTML page to OUT")
    chart.add_argument("--ascii", metavar="COLUMN", default=None, help="print a terminal histogram of COLUMN instead of the spec")
    chart.set_defaults(func=_cmd_chart)

    verify = leaf("verify", "re-run the harness and verify claims against it (POST /verify semantics)")
    verify.add_argument("name", metavar="NAME")
    verify.add_argument(
        "--claims",
        required=True,
        metavar="JSON",
        help="JSON list of claims, e.g. '[{\"name\": \"row_count\", \"value\": 42}]'",
    )
    verify.set_defaults(func=_cmd_verify)

    mcp = leaf("mcp", "launch the stdio MCP server (newline-delimited JSON-RPC 2.0)")
    mcp.set_defaults(func=_cmd_mcp)

    return parser


def _force_utf8_stdio() -> None:
    """Make stdout/stderr UTF-8-safe on every platform.

    Windows pipes default to the legacy code page (cp1252), which cannot encode
    the unicode block characters the ASCII chart preview uses — a hard crash
    on a plain ``chart --ascii`` run. UTF-8 with ``errors="replace"`` keeps
    output machine-parseable and never lets a bar glyph kill the process.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass  # already torn down / not reconfigurable (embedded, pytest)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: returns 0 on success, 1 on any handled error."""
    _force_utf8_stdio()
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except CliUsageError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 1
    if not hasattr(args, "func"):
        parser.print_help(sys.stderr)
        return 1
    try:
        return int(args.func(args))
    except CliUsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ToolArgumentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 — handled error -> friendly message + exit 1
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
