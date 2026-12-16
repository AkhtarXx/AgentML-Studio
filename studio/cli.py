"""studio/cli.py — argparse front-end to the studio (agent: studio-mcp-cli).

The CLI and MCP server share :class:`studio.mcp_server.StudioTools` for dataset
operations. The training-prep commands work with versioned split and fit
artifacts. Human mode prints stdlib-formatted tables, and ``--json`` prints
JSON payloads for machines.

Exit codes: 0 success, 1 handled error (friendly message on stderr) — and,
since Fix Wave 7, 1 also when `drift` reports blocker-severity findings
(warning/info findings never gate; a clean or warning-only drift stays 0) —
2 a `check`/`check --dupes` data problem.

Subcommands::

    ingest --name N (--file PATH | --url URL | --rows-json FILE)
           [--replace | --append] [--max-rows N] [--dictionary FILE] [--model NAME]
           [--goal '{"task": "classification", "target": "y", "metric": "PR-AUC"}']
    ls
    dict NAME [--import FILE] [--model NAME]   (auto dictionary + imported user definitions)
    explore NAME [--target COLUMN] [--version N]   (Orient: grain/keys/time/signals + 5 things to look at)
    rate_by NAME --by COLUMN [--target COLUMN] [--bins 10] [--time month] [--version N]
           (Interrogate: n/share/rate/lift per bin or level; n<5 suppressed)
    goal NAME [--task TASK] [--target COLUMN] [--metric TEXT] [--objective TEXT]
             [--fairness-column C]... [--do-not-use C]... [--time-budget TEXT]
             [--success TEXT] [--version N]   (record intent + auto-feasibility verdict)
    harness NAME [--refresh]
    export NAME [--odcs OUT.yaml] [--openlineage OUT.json]
    prep list-actions
    prep suggest NAME [--limit N]
    prep apply NAME ACTION_ID --params '<json>' [--force]
    prep split NAME --target COLUMN [--output FILE]
    prep fit-imputer NAME --manifest FILE --columns COLUMN [--output FILE]
    prep apply-imputer NAME --manifest FILE --state FILE --partition train|test
    prep verify-training NAME --manifest FILE [--state FILE]
    lineage NAME
    chart NAME KIND [--columns a,b] [--version N] [--html OUT] [--ascii COLUMN]
    verify NAME --claims '<json>' [--version N]
    runcard NAME [--version N]   (print the run card of a stored version)
    explain NAME --from vN --to vM   (what changed between two versions; facts only)
    eval-claims NAME (--add '<json>' | --list)   (persistent claims re-verified on every save)
    why NAME --row ID [--version N]  (row-fate chain: which entry/action/params moved a row)
    check --dupes CSV [--columns '<json>']  (standalone layered duplicate-payment screen; exit 2 on clusters)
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
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from libs.harness_core.fitted_imputation import (
    FittedImputation,
    apply_fitted_imputation,
    fit_imputation,
)
from libs.harness_core.models import AgentHarnessPayload
from libs.harness_core.training_split import SplitManifest, build_split_manifest, entity_overlap_warning, split_warnings
from services.orchestrator_service.verification import (
    ExecutionEvidence,
    check_training_execution_evidence,
)
from studio.charts import ascii_preview, render_html
from studio.datalake import DataLake
from studio.exporters import dump_odcs_yaml, export_odcs, export_openlineage_assertions
from studio.lineage import canonical_json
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

    # Wave 12 B1: parse the dictionary + goal contract BEFORE ingesting, so a
    # bad file is a fast usage error with no half-registered dataset. The
    # deeper goal validation (target column exists) needs the data and runs
    # after the ingest below.
    dictionary_spec: tuple[str, dict[str, dict[str, Any]]] | None = None
    if args.dictionary:
        from studio.datalake import parse_dictionary_file

        try:
            dictionary_spec = parse_dictionary_file(args.dictionary, dataset=args.name, model=args.model)
        except ValueError as exc:
            raise CliUsageError(f"--dictionary: {exc}") from None
    goal_spec: dict[str, Any] | None = None
    if args.goal is not None:
        goal_spec = _parse_json_argument(args.goal, "--goal")
        if not isinstance(goal_spec, dict):
            raise CliUsageError('--goal must be a JSON object like '
                                '\'{"task": "classification", "target": "churned", "metric": "PR-AUC"}\'')
        if "task" in goal_spec and goal_spec.get("task") not in (
            "classification", "regression", "forecast", "understand-only",
        ):
            raise CliUsageError('--goal task must be classification, regression, forecast or '
                                'understand-only (or omitted: inferred from the target)')

    if args.file:
        handle = tools.ingest_file(
            args.name, args.file, replace=args.replace, append=args.append,
            load_kwargs=load_kwargs, target=args.target,
        )
        source = f"file {args.file}"
    elif args.url:
        handle = tools.ingest_url(
            args.name, args.url, replace=args.replace, append=args.append,
            load_kwargs=load_kwargs, target=args.target,
        )
        source = f"url {args.url}"
    else:
        rows = _load_rows_json(args.rows_json)
        if args.max_rows is not None:
            rows = rows[: args.max_rows]
        handle = tools.lake.register_rows(
            args.name, rows, replace=args.replace, append=args.append, target=args.target
        ).model_dump()
        source = f"rows-json {args.rows_json}"

    dictionary_record = None
    if dictionary_spec is not None:
        dictionary_record = tools.lake.import_dictionary(
            args.name, dictionary_spec[1], dictionary_spec[0],
            version=handle.get("latest_version"),
        )
    goal_record = None
    if goal_spec is not None:
        try:
            goal_record = tools.lake.record_goal(
                args.name, goal_spec, version=handle.get("latest_version")
            )
        except ValueError as exc:
            # The dataset IS registered; only the goal contract failed. Say
            # both things honestly instead of hiding the half-applied flags.
            raise CliUsageError(
                f"{args.name!r} was ingested, but the goal was NOT recorded: {exc}"
            ) from None

    if args.json:
        _dump_json(handle)
    else:
        # --append is the file→vN+1 seam (P3/P5): the delivery lands as the
        # NEXT version of the existing dataset, so say which version it became.
        verb = f"appended version {handle.get('latest_version')} to" if args.append else "ingested"
        print(f"{verb} {handle.get('name')!r} from {source}")
        _print_handle(handle)
    # Wave 12 B1: the dictionary import + goal receipt lines (human mode:
    # stdout; --json mode: stderr so stdout stays pure JSON — the KC2 3.4
    # note convention).
    dictionary_note = None
    if dictionary_record is not None:
        unmatched = dictionary_record.get("unmatched_columns") or []
        dictionary_note = (
            f"imported data dictionary for v{dictionary_record['version']} from "
            f"{dictionary_record['source']}: {len(dictionary_record['columns'])} column(s) defined"
            + (f"; NOT in the dataset: {', '.join(unmatched)}" if unmatched else "")
        )
    goal_note = None
    if goal_record is not None:
        goal_note = (
            f"recorded goal for v{goal_record['version']}: task={goal_record['goal'].get('task')}"
            + (f", target={goal_record['goal'].get('target')!r}"
               if goal_record["goal"].get("target") else "")
            + (f", metric={goal_record['goal'].get('metric')!r}"
               if goal_record["goal"].get("metric") else "")
            + "; feasibility verdict recorded (see: goal " + str(args.name) + ")"
        )
    for note in (dictionary_note, goal_note):
        if note is None:
            continue
        if args.json:
            print(f"note: {note}", file=sys.stderr)
        else:
            print(f"note: {note}")
    # KC2 3.4: unnamed header cells auto-named at ingest surface as explicit
    # notes in the ingest output (stdout in human mode; stderr next to the
    # truncation warning in --json mode so stdout stays pure JSON).
    auto_named = (tools.lake.get_profile(args.name).metadata or {}).get("lake_auto_named_columns") or []
    auto_notes = [
        f"unnamed column at position {record.get('position')} auto-named {record.get('name')!r} "
        "(rename recorded in lineage)"
        for record in auto_named
        if isinstance(record, dict) and record.get("name")
    ]
    for note in auto_notes:
        if args.json:
            print(f"note: {note}", file=sys.stderr)
        else:
            print(f"note: {note}")
    if args.file or args.url:
        seen = (tools.lake.get_profile(args.name).metadata or {}).get("lake_rows_seen")
        if isinstance(seen, int) and seen > int(handle.get("row_count") or 0):
            print(f"warning: the source has {seen} rows but only the first {handle.get('row_count')} were "
                  "loaded; pass --max-rows N to load more", file=sys.stderr)
    return 0


def _cmd_warehouse_connect(args: argparse.Namespace) -> int:
    from studio.warehouse_catalog import connect_action

    try:
        if args.action == "session":
            from studio.warehouse_session import warehouse_console

            return warehouse_console(args, lambda: _tools_for(args).lake,
                                     lambda result: _dump_json(result, compact=args.json))
        if args.commands:
            raise CliUsageError("--commands requires the session action")
        _dump_json(connect_action(args, lambda: _tools_for(args).lake), compact=args.json)
    except KeyboardInterrupt:
        return 130
    return 0


def _cmd_warehouse_sync(args: argparse.Namespace) -> int:
    import time
    from contextlib import nullcontext
    from itertools import count

    from studio.warehouse import CONFIG_ENV, load_job, sync_job, warehouse_sync_session

    config = args.config or os.environ.get(CONFIG_ENV)
    if not config:
        raise CliUsageError(f"Pass --config or set {CONFIG_ENV}")
    if args.runs < 1 or ((args.watch or args.runs > 1) and args.interval < 1):
        raise CliUsageError("Use a positive run count and an interval of at least one second for repeated sync")
    job = load_job(config, args.job)
    lake = _tools_for(args).lake
    iterations = count() if args.watch else range(args.runs)
    session = (warehouse_sync_session(job)
               if not args.watch and args.runs > 1 and job.provider in {"databricks", "snowflake"}
               else nullcontext())
    try:
        with session as read_rows:
            for index in iterations:
                if index:
                    time.sleep(args.interval)
                _dump_json(sync_job(lake, args.job, job, read_rows=read_rows), compact=True)
    except KeyboardInterrupt:
        return 130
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
    imported: dict[str, Any] | None = None
    if args.import_file is not None:
        from studio.datalake import parse_dictionary_file

        try:
            source, columns = parse_dictionary_file(
                args.import_file, dataset=args.name, model=args.model
            )
        except ValueError as exc:
            raise CliUsageError(f"--import: {exc}") from None
        imported = tools.lake.import_dictionary(args.name, columns, source)
    dictionary = tools.get_dictionary(args.name)
    user = tools.lake.user_dictionary(args.name)
    if args.json:
        payload: dict[str, Any] = dict(dictionary)
        if user is not None:
            payload["user_dictionary"] = user
        _dump_json(payload)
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
    if user is not None:
        # Wave 12 B1 (Panel-3 gap #4): the imported user definitions print
        # BESIDE the auto facts — the full declared contract, including
        # columns the dataset no longer carries (visible, never trimmed).
        record = imported if imported is not None else user
        print(
            f"user dictionary (imported at v{record['version']} from {record['source']}): "
            f"{len(record['columns'])} column(s) defined"
        )
        _print_table(
            ["column", "role", "do_not_use", "tests", "description"],
            [
                [
                    column,
                    entry.get("role") or "-",
                    "yes" if entry.get("do_not_use") else "-",
                    ", ".join(entry.get("tests") or []) or "-",
                    _truncate(entry.get("description") or "-", 60),
                ]
                for column, entry in record["columns"].items()
            ],
        )
        unmatched = record.get("unmatched_columns") or []
        if unmatched:
            print(
                f"warning: {len(unmatched)} imported column(s) are NOT in the dataset: "
                f"{', '.join(unmatched)}"
            )
    return 0


def _orient_text(report: Any, name: str, version: int) -> str:
    """Render the Orient printout (Wave 12 B1; R1 §6.2's recommended surface).

    Every line is a FORMATTING of numbers ``eda.explore()`` already computed —
    the print order mirrors the day-one canon: packaging (rows/grain/entity/
    time) -> target alone -> ranked signals with leak flags -> missingness
    (co-missing + MNAR) -> monthly 3-sigma jumps -> label noise -> column
    alerts -> "Look at" (top 5 of the auto notes) -> the next-loop commands.
    Deterministic: same report -> same bytes.
    """
    lines: list[str] = []
    sampled = (f" (explored on an even {report.analysed_rows:,}-row sample)"
               if report.analysed_rows < report.rows else "")
    lines.append(f"{name} v{version} — {report.rows:,} rows × {len(report.columns)} columns{sampled}")
    if report.primary_key:
        grain = (f"one row per {report.primary_key[0]} (unique)" if len(report.primary_key) == 1
                 else f"one row per ({', '.join(report.primary_key)})")
    else:
        grain = "no unique key found: duplicates or event rows"
    if report.entity:
        grain += f"; {report.entity['entities']:,} distinct {report.entity['column']}"
    lines.append(f"Grain: {grain}")
    if report.entity:
        lines.append(f"Entity: {report.entity['column']} repeats "
                     f"(~{report.entity['rows_per_entity']:.1f} rows each) → split by {report.entity['column']}")
    if report.time:
        # trim the stored ISO stamps to their date part (eda records
        # tz-aware isoformat; the Orient printout shows the span, not the zone)
        lines.append(f"Time: {report.time['column']} from {report.time['min'].split('T')[0]} "
                     f"to {report.time['max'].split('T')[0]} ({report.time['days']} days)")
    lines.append("")
    if report.target_summary:
        target_line = f"Target: {report.target_summary['description']}"
        if report.target_summary.get("minority_share", 1) < 0.05:
            target_line += " — RARE: use AUC/PR-AUC, not accuracy"
        lines.append(target_line)
    if report.signals:
        lines.append("Strongest links to the target (alone):")
        lines += [
            f"  {signal['column']:<24} {signal['strength']:.3f}  {signal['kind']}"
            + ("   <- TOO STRONG: leak?" if signal["suspicious"] else "")
            for signal in report.signals[:10]
        ]
    missing_lines = [
        f"  {' + '.join(combo['columns'])} missing together in {combo['rows']:,} rows — "
        "one upstream source or join?"
        for combo in report.missingness.get("co_missing", [])
    ]
    missing_lines += [
        f"  whether {column} is missing predicts the target (AUROC {auc:.2f}) — MNAR; "
        "keep a missing flag and check it is not a leak"
        for column, auc in sorted(report.missingness.get("predicts_target", {}).items())
    ]
    if missing_lines:
        lines.append("Missingness:")
        lines += missing_lines
    lines += [
        f"Over time: {period['period']}: {period['what']} jumps ({period['detail']}) — "
        "outage, backfill or logging change?"
        for period in report.over_time
    ]
    if report.conflicting_labels:
        lines.append(f"Label noise: {report.conflicting_labels:,} groups of identical feature "
                     "rows carry different labels")
    lines.append(f"Columns ({len(report.columns)}): [kind | missing% | distinct | stats | flags]")
    for column in report.columns:
        stats = (f"min {column['min']:g} / median {column['median']:g} / max {column['max']:g}"
                 if column.get("median") is not None
                 else "top " + ", ".join(f"{value} ({count})" for value, count in column.get("top", [])[:3]))
        flags = f"  [{'; '.join(column['flags'])}]" if column["flags"] else ""
        lines.append(f"  {column['name']:<24} {column['kind']:<11} {column['missing_pct']:5.1f}%  "
                     f"{column['distinct']:>9,}  {stats}{flags}")
    lines.append("")
    notes = report.notes[:5]
    if notes:
        lines.append(f"Look at (top {len(notes)} of the auto notes):")
        lines += [f"  {index}. {note}" for index, note in enumerate(notes, start=1)]
    else:
        lines.append("Look at: the day-one checklist flagged nothing")
    target_arg = f" --target {report.target}" if report.target else ""
    candidates = ([signal["column"] for signal in report.signals if not signal["suspicious"]]
                 or [signal["column"] for signal in report.signals]
                 or [column["name"] for column in report.columns if column["name"] != report.target])
    by = candidates[0] if candidates else "COLUMN"
    lines.append("")
    lines.append(f"Next: studio rate_by {name} --by {by}{target_arg}   (the loop: n/share/rate/lift per bin)")
    lines.append(f"      studio chart {name} --kind profile_dashboard")
    lines.append(f"      studio goal {name}{target_arg}   (record intent + feasibility verdict)")
    lines.append(f"      studio check {name}{target_arg}   (hygiene gates)")
    return "\n".join(lines)


def _cmd_explore(args: argparse.Namespace) -> int:
    """``studio explore NAME [--target COLUMN]`` — the Orient step (Panel-3 gap #1).

    The engine is ``eda.explore()`` (API/MCP-only until now — the Panel's #1
    blocker, confirmed by two experts). The command runs on the lake's own
    analysis-sample basis — the SAME strided ≤50k sample the harness profiles
    every version from (``_typed_sample``), with the registry's TRUE row count
    passed through as ``total_rows`` so the printout discloses the sampling
    instead of hiding it (scale-safe: never a full materialization).
    """
    from studio import eda

    lake = _tools_for(args).lake
    version = args.version if args.version is not None else lake.latest_version(args.name)
    lake._require_stored_version(args.name, version)
    row_count, _ = lake._version_row_counts(args.name, version)
    rows = lake._typed_sample(args.name, version)
    target = args.target or lake._stored_target(args.name)
    present = set(rows[0]) if rows else set()
    if target is not None and target not in present:
        raise CliUsageError(f"target {target!r} is not a column of {args.name!r} v{version}")
    report = eda.explore(rows, target=target, total_rows=row_count)
    if args.json:
        _dump_json(report.to_dict())
        return 0
    print(_orient_text(report, args.name, version))
    return 0


#: R1 §6.4: categorical levels cap — top 15 by count, the rest fold into "(other)".
_RATE_BY_MAX_LEVELS = 15
#: Statistical-disclosure convention (charts.py MIN_CELL_DEFAULT): cells under
#: this many rows show no rate — never a percentage out of a handful of rows.
_RATE_BY_MIN_CELL = 5
#: rate_by --time period -> agg_time_series freq (the chart layer's freq set is
#: daily/weekly/monthly — a quarterly ask renders at monthly granularity, the
#: closest supported period, and the record says so).
_RATE_BY_FREQ = {"month": "monthly", "week": "weekly", "quarter": "monthly"}


def _rate_by_chart_sidecar(lake: Any, name: str, version: int, by: str,
                           target: str | None, time_period: str | None) -> dict[str, Any] | None:
    """The ask's auto-registered chart sidecar (wave 12 C, fix 6 — R1 §6.4:
    "one auto-registered chart sidecar (feature_vs_target, or agg_time_series
    with --time)"; the W12-B2 cli.py wiring note closes here: the loop is
    question -> table -> picture, all recorded).

    ``feature_vs_target`` on the ask's ``--by`` column (the supervised
    workhorse — the rate curve the table just tabulated), or
    ``agg_time_series`` when ``--time`` was asked (the rate-drift view over
    the dataset's datetime column). Written next to the dataset as a
    deterministic per-ask HTML file (the same ask regenerates the same
    bytes), recorded on the questions-log entry with its sha256. None (and
    never an error for the loop) when there is no target to chart or the
    emission fails — the table already answered the question.
    """
    if target is None:
        return None
    try:
        import hashlib
        import json as _json
        from pathlib import Path as _Path

        from studio.charts import make_chart, render_html

        freq = None
        columns = [by, target]
        if time_period is not None:
            time_column = next((column.name for column in lake.get_profile(name).columns
                                if str(column.dtype) == "datetime"), None)
            if time_column is None:
                return None
            freq = _RATE_BY_FREQ.get(time_period, "monthly")
            columns = [time_column, target]
        spec = (make_chart(lake, name, "agg_time_series", columns=columns,
                           version=version, freq=freq)
                if time_period is not None else
                make_chart(lake, name, "feature_vs_target", columns=columns, version=version))
        digest = hashlib.sha256(
            f"{by}|{target}|{time_period}|{version}".encode("utf-8")).hexdigest()[:16]
        out_path = _Path(lake._dataset_dir(name)) / f"rate_by_chart_{digest}.html"
        render_html([spec], f"{name} v{version} — rate by {by}", out_path)
        record = {"kind": ("agg_time_series" if time_period is not None else "feature_vs_target"),
                  "file": out_path.name,
                  "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
                  "columns": columns}
        if time_period is not None:
            record["requested_period"] = time_period
            if time_period == "quarter":
                record["note"] = ("quarterly drift rendered at monthly granularity (the chart "
                                  "layer's freq set is daily/weekly/monthly)")
        return record
    except Exception:  # noqa: BLE001 — the chart is a sidecar, never the answer
        return None


def _rate_by_result(lake: Any, name: str, version: int, by: str, target: str | None,
                    bins: int, time_period: str | None) -> dict[str, Any]:
    """The rate_by computation (R1 §6.4): n/share/rate/lift per bin or level.

    Numeric ``--by`` columns are quantile-binned with the SAME
    ``_quantile_bins`` eda uses; categorical columns show levels (top 15 by
    count, rest -> "(other)"); null/unparsed values get their own "(missing)"
    row — MNAR is visible, never silently dropped. Per-group ``strength`` is
    the column-level grouped AUROC (``_grouped_auroc``) with the > 0.95 leak
    marker explore uses. ``--time`` adds per-period overall target-rate rows
    (the rate-drift view). This is a VIEW, never a fitted transform.
    """
    from libs.harness_core.profiler import parse_dirty_numeric
    from libs.harness_core.sota_stats import _grouped_auroc, _quantile_bins
    from libs.harness_core.training_split import normalize_timestamp

    row_count, _ = lake._version_row_counts(name, version)
    rows = lake._typed_sample(name, version)
    present = set(rows[0]) if rows else set()
    if by not in present:
        raise CliUsageError(f"--by column {by!r} is not in dataset {name!r} v{version}")
    if target is not None and target not in present:
        raise CliUsageError(f"--target column {target!r} is not in dataset {name!r} v{version}")
    if bins < 2:
        raise CliUsageError("--bins must be >= 2")

    by_values = [parse_dirty_numeric(row.get(by)) if row.get(by) is not None else None
                 for row in rows]
    non_null = [value for value in by_values if value is not None]
    # eda's rule (eda.py:123): numeric when >= 95% of present values parse
    is_numeric = bool(non_null) and len(non_null) >= 0.95 * max(
        len([row for row in rows if row.get(by) is not None]), 1
    )

    labels: list[str | None] = []
    if is_numeric:
        finite = sorted(non_null)  # parse_dirty_numeric already dropped NaN/Inf
        if finite:
            # The SAME quantile cuts eda uses: _quantile_bins computes its cuts
            # from the sorted column, so calling it on the parsed values IN ROW
            # ORDER shares the cuts and keeps the indices aligned to the rows.
            indices = _quantile_bins(non_null, bins)
            edges = [finite[0]] + [finite[int(len(finite) * k / bins)] for k in range(1, bins)] + [math.inf]
            position = 0
            for value in by_values:
                if value is None:
                    labels.append(None)
                    continue
                index = indices[position]
                position += 1
                low_text = "-inf" if index == 0 else f"{edges[index]:g}"
                labels.append(f"{low_text}..{edges[index + 1]:g}")
        else:
            is_numeric = False
    if not is_numeric:
        counts: dict[str, int] = {}
        for row in rows:
            value = row.get(by)
            if value is None or str(value).strip() == "":
                continue
            level = str(value).strip()
            counts[level] = counts.get(level, 0) + 1
        top = sorted(counts, key=lambda level: (-counts[level], level))[:_RATE_BY_MAX_LEVELS]
        top_set = set(top)
        for row in rows:
            value = row.get(by)
            if value is None or str(value).strip() == "":
                labels.append(None)
                continue
            level = str(value).strip()
            labels.append(level if level in top_set else "(other)")

    pairs: list[tuple[str | None, float | None]] = []
    for label, row in zip(labels, rows):
        raw = row.get(target) if target is not None else None
        pairs.append((label, None if raw is None else (parse_dirty_numeric(raw) or 0.0)))

    total_rows = len(rows)
    answered = [(label, y) for label, y in pairs if label is not None]
    if target is not None:
        ys_all = [y for _, y in pairs if y is not None]
        overall_rate = (sum(ys_all) / len(ys_all)) if ys_all else None
        strength = (_grouped_auroc([label for label, _ in answered],
                                   [y for _, y in answered if y is not None])
                    if len([y for _, y in pairs if y is not None]) else None)
    else:
        overall_rate = None
        strength = None

    grouped: dict[str | None, list[int]] = {}
    for index, (label, _) in enumerate(pairs):
        grouped.setdefault(label, []).append(index)

    def order_key(label: str) -> tuple[int, Any]:
        if label == "(missing)":
            return (2, label)
        if label == "(other)":
            return (1, label)
        if is_numeric:
            low = label.split("..")[0]
            return (0, float(low))  # numeric bins by their lower edge, not lexically
        return (0, f"{len(grouped[label]):>12} {label}")  # count desc, name asc

    groups: list[dict[str, Any]] = []
    for label in sorted((key for key in grouped if key is not None), key=order_key):
        members = grouped[label]
        entry: dict[str, Any] = {
            "label": label,
            "n": len(members),
            "share": round(len(members) / total_rows, 4) if total_rows else 0.0,
        }
        if target is not None:
            ys = [pairs[index][1] for index in members if pairs[index][1] is not None]
            if len(members) < _RATE_BY_MIN_CELL:
                entry.update(target_rate=None, lift=None, suppressed=True)
            else:
                rate = sum(ys) / len(ys) if ys else None
                entry["target_rate"] = round(rate, 4) if rate is not None else None
                entry["lift"] = (round(rate / overall_rate, 3)
                                 if rate is not None and overall_rate else None)
                entry["suppressed"] = False
        groups.append(entry)
    if None in grouped:
        members = grouped[None]
        entry = {"label": "(missing)", "n": len(members),
                 "share": round(len(members) / total_rows, 4) if total_rows else 0.0}
        if target is not None:
            ys = [pairs[index][1] for index in members if pairs[index][1] is not None]
            if len(members) < _RATE_BY_MIN_CELL:
                entry.update(target_rate=None, lift=None, suppressed=True)
            else:
                rate = sum(ys) / len(ys) if ys else None
                entry["target_rate"] = round(rate, 4) if rate is not None else None
                entry["lift"] = (round(rate / overall_rate, 3)
                                 if rate is not None and overall_rate else None)
                entry["suppressed"] = False
        groups.append(entry)

    over_time: list[dict[str, Any]] | None = None
    if time_period is not None:
        time_column = next(
            (column.name for column in lake.get_profile(name).columns
             if str(column.dtype) == "datetime"),
            None,
        )
        if time_column is None:
            raise CliUsageError(f"--time {time_period} needs a datetime column; dataset {name!r} "
                                "has none (explore reports Time: - when there is no date column)")
        periods: dict[str, list[float | None]] = {}
        for row in rows:
            stamp = normalize_timestamp(row.get(time_column))
            if stamp is None:
                continue
            if time_period == "month":
                key = stamp.strftime("%Y-%m")
            elif time_period == "week":
                iso = stamp.isocalendar()
                key = f"{iso[0]}-W{iso[1]:02d}"
            else:
                key = f"{stamp.year}-Q{(stamp.month - 1) // 3 + 1}"
            periods.setdefault(key, []).append(
                None if target is None else (parse_dirty_numeric(row.get(target)) or 0.0)
                if row.get(target) is not None else None,
            )
        over_time = []
        for key in sorted(periods):
            ys = [y for y in periods[key] if y is not None]
            entry = {"period": key, "n": len(periods[key])}
            if target is not None:
                if len(ys) < _RATE_BY_MIN_CELL:
                    entry.update(target_rate=None, suppressed=True)
                else:
                    entry.update(target_rate=round(sum(ys) / len(ys), 4), suppressed=False)
            over_time.append(entry)

    return {
        "dataset": name,
        "version": version,
        "by": by,
        "target": target,
        "bins": bins if is_numeric else None,
        "overall_rate": round(overall_rate, 4) if overall_rate is not None else None,
        "strength": round(strength, 4) if strength is not None else None,
        "strength_kind": "grouped AUROC" if strength is not None else None,
        "leak": bool(strength is not None and strength > 0.95),
        "min_cell": _RATE_BY_MIN_CELL,
        "groups": groups,
        "over_time": over_time,
        "rows": row_count,
        "analysed_rows": len(rows),
        "sampled": len(rows) < row_count,
    }


def _cmd_rate_by(args: argparse.Namespace) -> int:
    """``studio rate_by NAME --by COL`` — the Interrogate primitive (audit gap #2).

    The day-one loop's one question: "target rate by X?" — n / share / rate /
    lift per quantile bin or level on the same sampled basis explore uses,
    n<5 cells suppressed, the >0.95 leak marker, and optional per-period
    drift rows. Every ask is appended to the dataset's questions log.
    """
    lake = _tools_for(args).lake
    version = args.version if args.version is not None else lake.latest_version(args.name)
    lake._require_stored_version(args.name, version)
    target = args.target or lake._stored_target(args.name)
    result = _rate_by_result(lake, args.name, version, args.by, target, args.bins, args.time)

    # Wave 12 C (fix 6, R1 §6.4): the ask ALSO auto-registers its chart
    # sidecar — the loop closes: question -> table -> picture, all recorded.
    # A chart failure never breaks the loop (the questions-log precedent).
    chart_record = _rate_by_chart_sidecar(lake, args.name, version, args.by, target, args.time)

    # The loop's memory (audit step 3: "per-dataset questions log"). A log
    # failure never breaks the loop — the table already answered the question.
    try:
        lake.append_question(args.name, {
            "kind": "rate_by", "by": args.by, "target": target, "bins": args.bins,
            "time": args.time, "version": version, "chart": chart_record,
        })
    except Exception as exc:  # noqa: BLE001 — advisory log, never the answer
        print(f"warning: questions log not updated ({type(exc).__name__}: {exc})", file=sys.stderr)

    if args.json:
        result["chart"] = chart_record
        _dump_json(result)
        return 0
    sampled = (f" of {result['rows']:,} rows (even sample)" if result["sampled"] else "")
    print(f"target rate by {args.by!r} — {args.name} v{version}, "
          f"{result['analysed_rows']:,} rows analysed{sampled}")
    headers = ["bin/level", "n", "share"]
    if result["target"] is not None:
        headers += ["rate", "lift"]
    table_rows = []
    for group in result["groups"]:
        row = [group["label"], group["n"], f"{group['share']:.1%}"]
        if result["target"] is not None:
            row += ["-" if group.get("suppressed") else f"{group['target_rate']:.1%}",
                    "-" if group.get("suppressed") or group.get("lift") is None
                    else f"{group['lift']:.2f}x"]
        table_rows.append(row)
    _print_table(headers, table_rows)
    if result["target"] is not None and result["overall_rate"] is not None:
        print(f"overall target rate: {result['overall_rate']:.1%}")
    if result["strength"] is not None:
        marker = "   <- TOO STRONG: leak?" if result["leak"] else ""
        print(f"column strength ({result['strength_kind']}): {result['strength']:.3f}{marker}")
    suppressed = sum(1 for group in result["groups"] if group.get("suppressed"))
    if suppressed:
        print(f"note: {suppressed} cell(s) with n < {result['min_cell']} suppressed "
              "(statistical-disclosure convention)")
    if result["over_time"] is not None:
        print(f"rate over time ({args.time}):")
        for entry in result["over_time"]:
            rate = (f"{entry['target_rate']:.1%}" if entry.get("target_rate") is not None
                    else "- (suppressed)" if entry.get("suppressed") else "-")
            print(f"  {entry['period']:<10} n {entry['n']:>7,}  rate {rate}")
    if chart_record is not None:
        # Wave 12 C (fix 6): the picture is part of the answer — the sidecar
        # the ask auto-registered, linked here and on the questions-log entry.
        print(f"chart sidecar: {chart_record['file']} "
              f"({chart_record['kind']}/{' vs '.join(chart_record['columns'])})")
    return 0


def _cmd_goal(args: argparse.Namespace) -> int:
    """``studio goal NAME`` — the GOAL step: intent elicitation, recorded + echoed.

    CRISP-DM business understanding as a RECORDED CONTRACT (R1 §4): target
    column -> task -> metric + constraints, exactly the converged AutoML
    intake (Vertex/Watson/H2O/DataRobot), plus the owner's objective in their
    own words. With flags: records the contract + the deterministic
    auto-feasibility verdict (what this data SUPPORTS, from explore's stats)
    as a version-attached sidecar. With no flags: re-prints the recorded goal
    (replayable). Not a chatbot — a recorded contract.
    """
    lake = _tools_for(args).lake
    intent = {
        "task": args.task,
        "target": args.target,
        "metric": args.metric,
        "objective": args.objective,
        "success": args.success,
        "constraints": {
            "fairness_columns": args.fairness_column or None,
            "do_not_use_columns": args.do_not_use or None,
            "time_budget": args.time_budget,
        },
    }
    has_intent = any(value is not None for key, value in intent.items() if key != "constraints") or (
        intent["constraints"]["fairness_columns"] is not None
        or intent["constraints"]["do_not_use_columns"] is not None
        or intent["constraints"]["time_budget"] is not None
    )
    if not has_intent:
        record = lake.get_goal(args.name, args.version)
        if record is None:
            print(f"no goal recorded for {args.name!r} — record one with --task "
                  "(classification|regression|forecast|understand-only), usually also --target")
            return 0
    else:
        try:
            record = lake.record_goal(
                args.name, {key: value for key, value in intent.items() if value is not None},
                version=args.version,
            )
        except ValueError as exc:
            raise CliUsageError(str(exc)) from None
    if args.json:
        _dump_json(record)
        return 0
    goal = record["goal"]
    print(f"recorded goal for {record['dataset']!r} v{record['version']}: "
          f"task={goal.get('task')}"
          + (f", target={goal.get('target')!r}" if goal.get("target") else "")
          + (f", metric={goal.get('metric')!r}" if goal.get("metric") else ""))
    if goal.get("objective"):
        print(f"objective (owner's words): {goal['objective']}")
    if goal.get("success"):
        print(f"success looks like: {goal['success']}")
    print(f"feasibility (deterministic, from explore on the {record['analysed_rows']:,}-row "
          "analysis basis):")
    for line in record["feasibility"]:
        print(f"  - {line}")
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


def _write_training_result(args: argparse.Namespace, payload: Any) -> None:
    if not args.output:
        _dump_json(payload, compact=args.json)
        return
    serialized = json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False)
    with Path(args.output).open("x", encoding="utf-8") as output:
        output.write(serialized + "\n")


def _training_snapshot(args: argparse.Namespace) -> tuple[SplitManifest, list[dict[str, Any]]]:
    manifest = SplitManifest.model_validate_json(Path(args.manifest).read_text(encoding="utf-8-sig"))
    if manifest.dataset != args.name:
        raise CliUsageError(f"manifest dataset {manifest.dataset!r} does not match {args.name!r}")
    return manifest, _tools_for(args).lake.get_snapshot_rows(args.name, manifest.version)


def _cmd_prep_split(args: argparse.Namespace) -> int:
    lake = _tools_for(args).lake
    version = args.version if args.version is not None else lake.latest_version(args.name)
    rows = lake.get_snapshot_rows(args.name, version)
    manifest = build_split_manifest(
        args.name, version, rows, target=args.target, test_fraction=args.test_fraction,
        seed=args.seed, group_column=args.group_column, time_column=args.time_column,
        cutoff=args.cutoff, gap_seconds=args.gap_seconds,
    )
    for warning in [*split_warnings(manifest), *entity_overlap_warning(rows, args.name, args.group_column)]:
        print(f"warning: {warning}", file=sys.stderr)
    _write_training_result(args, manifest.model_dump(mode="json"))
    return 0


def _cmd_prep_fit_imputer(args: argparse.Namespace) -> int:
    manifest, rows = _training_snapshot(args)
    state = fit_imputation(rows, manifest, columns=args.columns, statistic=args.statistic)
    _write_training_result(args, state.model_dump(mode="json"))
    return 0


def _cmd_prep_apply_imputer(args: argparse.Namespace) -> int:
    manifest, rows = _training_snapshot(args)
    state = FittedImputation.model_validate_json(Path(args.state).read_text(encoding="utf-8-sig"))
    transformed = apply_fitted_imputation(rows, manifest, state, partition=args.partition)
    _write_training_result(args, transformed)
    return 0


def _cmd_prep_verify_training(args: argparse.Namespace) -> int:
    manifest, rows = _training_snapshot(args)
    fitted = json.loads(Path(args.state).read_text(encoding="utf-8-sig")) if args.state else None
    evidence = ExecutionEvidence(
        split_manifest=manifest.model_dump(mode="json"),
        fitted_imputation=fitted,
        verify_imputation=args.require_imputer,
    )
    claim = check_training_execution_evidence(
        evidence, dataset_name=args.name, rows=rows, version=manifest.version,
    )
    _dump_json(claim.model_dump(mode="json"), compact=args.json)
    return 0 if claim.status == "verified" else 1




def _read_config(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise CliUsageError(f"{path} must contain a JSON object")
    return value


def _cmd_drift(args: argparse.Namespace) -> int:
    from studio.data_quality import DriftPolicy, compare_versions

    lake = _tools_for(args).lake
    candidate = DriftPolicy.model_validate(_read_config(args.candidate_policy)) if args.candidate_policy else None
    result = compare_versions(
        lake, args.name, reference_version=args.reference_version,
        candidate_version=args.version if args.version is not None else lake.latest_version(args.name),
        policy=DriftPolicy.model_validate(_read_config(args.policy)), candidate_policy=candidate,
    )
    _write_training_result(args, result)
    # Fix Wave 7 (P3: "_cmd_drift still returns 0 unconditionally — receipt
    # blockers don't gate"): blocker-severity findings now gate the exit code
    # the way `check`'s data problems do — 1 on any FAILED blocker check, 0 on
    # a clean or warning-only comparison (warnings are advisory, same
    # severity discipline as the save receipts). The report is always written
    # first, so a gating run still leaves the full drift receipt behind.
    blockers = [
        check for check in result.get("checks") or []
        if not check.get("passed") and str(check.get("severity")) == "blocker"
    ]
    return 1 if blockers else 0


def _verified_materialization(args, artifact, rows, kind, lake):
    provenance = {"kind": kind, "origin_version": "1", "output_hash": artifact["output_hash"],
                  "artifact_hash": hashlib.sha256(canonical_json(artifact).encode("utf-8")).hexdigest(),
                  "input_hash": artifact.get("source_hash") or artifact["anchor_hash"]}
    receipt = {"status": "verified", **provenance, "rows": len(rows)}
    if args.register_as:
        if args.output:
            raise CliUsageError("use stdout for the receipt when registering a new dataset")
        handle = lake.register_rows(args.register_as, rows, provenance=provenance)
        receipt["registered"] = handle.model_dump(mode="json")
    _write_training_result(args, receipt)


def _cmd_relate(args: argparse.Namespace) -> int:
    from studio.relational import RelationalPlan, build_relational_features, verify_relational_features

    if args.register_as and not args.verify_run:
        raise CliUsageError("--register-as requires a saved --verify-run artifact")
    lake = _tools_for(args).lake
    if args.verify_run:
        artifact = _read_config(args.verify_run)
        rows = verify_relational_features(lake, artifact)
        _verified_materialization(args, artifact, rows, "point_in_time_join", lake)
    else:
        plan = RelationalPlan.model_validate(_read_config(args.plan))
        _write_training_result(args, build_relational_features(lake, plan))
    return 0


def _cmd_project_json(args: argparse.Namespace) -> int:
    from studio.json_projection import ProjectionPlan, project_json, verify_projection

    if args.register_as and not args.verify_run:
        raise CliUsageError("--register-as requires a saved --verify-run artifact")
    source = Path(args.source)
    if args.verify_run:
        artifact = _read_config(args.verify_run)
        rows = verify_projection(source, artifact)
        lake = _tools_for(args).lake if args.register_as else None
        _verified_materialization(args, artifact, rows, "json_projection", lake)
    else:
        plan = ProjectionPlan.model_validate(_read_config(args.plan))
        _write_training_result(args, project_json(source, plan))
    return 0


def _cmd_forecast(args: argparse.Namespace) -> int:
    from studio.forecast import ForecastPlan, benchmark_forecast, verify_forecast

    lake = _tools_for(args).lake
    if args.verify_run:
        artifact = _read_config(args.verify_run)
        verify_forecast(lake, artifact)
        _write_training_result(args, {"status": "verified", "source_hash": artifact["source_hash"]})
        return 0
    plan = ForecastPlan.model_validate(_read_config(args.plan))
    report = benchmark_forecast(lake, plan)
    _write_training_result(args, report)
    return 0 if report["status"] == "scored" else 1


def _cmd_graph_audit(args: argparse.Namespace) -> int:
    from studio.graph_audit import GraphPlan, audit_graph, verify_graph

    lake = _tools_for(args).lake
    if args.verify_run:
        artifact = _read_config(args.verify_run)
        verify_graph(lake, artifact)
        _write_training_result(args, {"status": "verified", "edge_hash": artifact["edge_hash"]})
    else:
        plan = GraphPlan.model_validate(_read_config(args.plan))
        _write_training_result(args, audit_graph(lake, plan))
    return 0


def _cmd_benchmark_imputation(args: argparse.Namespace) -> int:
    from libs.harness_core.training_split import verify_split_manifest
    from studio.missingness import evaluate_imputation

    manifest, rows = _training_snapshot(args)
    verify_split_manifest(manifest, rows)
    if args.column not in manifest.columns or args.column == manifest.target:
        raise CliUsageError("imputation benchmark requires an observed feature column")
    result = evaluate_imputation(
        [rows[index] for index in manifest.train_indices], [rows[index] for index in manifest.test_indices],
        column=args.column, numeric=not args.categorical, fraction=args.fraction,
        seed=manifest.seed, strategy=args.strategy, covariate=args.covariate, time_column=manifest.time_column,
        group_column=manifest.group_column, sentinels=tuple(args.sentinel or []),
        neighbors=_read_config(args.neighbor_graph) if args.neighbor_graph else None,
    )
    result["manifest_hash"] = manifest.manifest_hash
    _write_training_result(args, result)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from studio.trainer import TrainingConfig, train_baseline, verify_training_run, write_training_run

    manifest, rows = _training_snapshot(args)
    if args.verify_run:
        verify_training_run(rows, manifest, _read_config(args.verify_run))
        _write_training_result(args, {"status": "verified", "manifest_hash": manifest.manifest_hash})
    else:
        config = TrainingConfig.model_validate(_read_config(args.config))
        report = train_baseline(rows, manifest, config)
        for warning in report.get("warnings", []):
            print(f"warning: {warning}", file=sys.stderr)
        if args.output:
            # Wave 11 (fix C, KC12c): the artifact-slim writer — identical
            # bytes for every run whose models stay under the sidecar
            # threshold; oversized models (the RF member's 300-tree forest,
            # a measured 4.76GB run JSON) move to side files next to the run
            # JSON with the manifest reference recorded in their place.
            write_training_run(report, args.output)
        else:
            _write_training_result(args, report)
    return 0


def _read_prediction_rows(path, required):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []) or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("CSV requires distinct headers with all requested columns")
        return list(reader)


def _cmd_normalize_text(args: argparse.Namespace) -> int:
    import shutil
    from tempfile import TemporaryFile
    from studio.text_normalization import TokenNormalizer, read_sentences

    if Path(args.train).samefile(args.predict):
        raise ValueError("Normalization training and prediction files must be independent")
    destination = Path(args.output)
    if destination.exists():
        raise ValueError("Normalization requires a new output file")
    normalizer = TokenNormalizer(args.language)
    result = normalizer.fit(args.train)
    count = 0
    with TemporaryFile(mode="w+", encoding="utf-8", newline="") as stream:
        for sentence, rows in read_sentences(args.predict):
            normalized = normalizer.predict_sentence([row[1] for row in rows])
            for (token_id, _), after in zip(rows, normalized, strict=True):
                stream.write(json.dumps({"id": f"{sentence}_{token_id}", "after": after}, ensure_ascii=False) + "\n")
            count += len(rows)
        if not count:
            raise ValueError("Expected at least one prediction token")
        stream.seek(0)
        with destination.open("x", encoding="utf-8", newline="") as output:
            shutil.copyfileobj(stream, output)
    result["prediction_rows"] = count
    _dump_json(result, compact=args.json)
    return 0


def _cmd_text_multilabel_train(args: argparse.Namespace) -> int:
    from studio.text_multilabel import classify_multilabel

    fields = {*args.labels, args.id, args.text_column}
    if len(fields) != len(args.labels) + 2:
        raise ValueError("Text, label and identifier columns must be distinct")
    train = _read_prediction_rows(args.train, fields)
    test = _read_prediction_rows(args.predict, {args.id, args.text_column})
    ids = [row[args.id] for row in test]
    if any(not value for value in ids) or len(set(ids)) != len(ids) or set(ids) & {row[args.id] for row in train}:
        raise ValueError("Expected unique prediction IDs disjoint from training")
    labels = [[int(row[name] or "missing label") for name in args.labels] for row in train]
    result = classify_multilabel(
        [row[args.text_column] or "" for row in train], labels,
        [row[args.text_column] or "" for row in test], seed=args.seed, hash_features=args.hash_features,
    )
    result["probabilities"] = result["probabilities"].tolist()
    result["prediction_ids"] = ids
    result["labels"] = args.labels
    _write_training_result(args, result)
    return 0


def _cmd_text_train(args: argparse.Namespace) -> int:
    from studio.text import classify_text

    if args.target == args.id or args.text_column in {args.target, args.id}:
        raise ValueError("Text, target and identifier columns must be distinct")
    train = _read_prediction_rows(args.train, {args.text_column, args.target})
    test = _read_prediction_rows(args.predict, {args.text_column, args.id})
    ids = [row[args.id] for row in test]
    if any(not identifier for identifier in ids) or len(set(ids)) != len(ids):
        raise ValueError("Prediction identifiers must be nonempty and unique")
    result = classify_text(
        [row[args.text_column] for row in train], [row[args.target] for row in train],
        [row[args.text_column] for row in test], seed=args.seed, max_features=args.max_features,
        metric=args.metric,
    )
    result["probabilities"] = result["probabilities"].tolist()
    result["prediction_ids"] = ids
    _write_training_result(args, result)
    return 0


def _cmd_image_train(args: argparse.Namespace) -> int:
    from studio.image import classify_images, iter_zip_images, load_rgb_zip

    if args.id == args.target:
        raise ValueError("Image identifier and target columns must be distinct")
    train = _read_prediction_rows(args.train_labels, {args.id, args.target})
    test = _read_prediction_rows(args.predict_ids, {args.id})
    fit_ids = [row[args.id] for row in train]
    prediction_ids = [row[args.id] for row in test]
    labels = [row[args.target] for row in train]
    if any(not value or not value.strip() for value in (*fit_ids, *prediction_ids, *labels)):
        raise ValueError("Image identifiers and training labels must be nonempty")
    if set(fit_ids) & set(prediction_ids):
        raise ValueError("Training and prediction image identifiers overlap")
    if args.encoder == "efficientnet-b0":
        from contextlib import closing
        from itertools import chain

        from studio.image_transfer import classify_embeddings, encode_images

        if args.metric != "log_loss" or args.horizontal_flip:
            raise ValueError("EfficientNet requires log_loss and does not support horizontal flip")
        with closing(iter_zip_images(args.train_images, fit_ids)) as fit_streams, closing(
            iter_zip_images(args.predict_images, prediction_ids)
        ) as prediction_streams:
            features, weights, device = encode_images(chain(fit_streams, prediction_streams))
        result = classify_embeddings(features[:len(fit_ids)], labels, features[len(fit_ids):], seed=args.seed)
        result.update(encoder=args.encoder, weights=weights, device=device)
    else:
        result = classify_images(
            load_rgb_zip(args.train_images, fit_ids, size=args.size), labels,
            load_rgb_zip(args.predict_images, prediction_ids, size=args.size),
            metric=args.metric, seed=args.seed, epochs=args.epochs, flip=args.horizontal_flip,
        )
    result["prediction_ids"] = prediction_ids
    result["probabilities"] = result["probabilities"].tolist()
    _write_training_result(args, result)
    return 0


def _cmd_audio_train(args: argparse.Namespace) -> int:
    from studio.audio import classify_audio, group_validation_indices, load_audio_zip

    columns = [args.id, args.target, *([args.group] if args.group else [])]
    if len(set(columns)) != len(columns):
        raise ValueError("Audio identifier, label and group columns must be distinct")
    train = _read_prediction_rows(args.train_labels, set(columns))
    test = _read_prediction_rows(args.predict_ids, {args.id})
    fit_ids = [row[args.id] for row in train]
    prediction_ids = [row[args.id] for row in test]
    labels = [row[args.target] for row in train]
    groups = [row[args.group] for row in train] if args.group else []
    if any(not value or not value.strip() for value in (*fit_ids, *prediction_ids, *labels, *groups)):
        raise ValueError("Audio identifiers, labels and groups must be nonempty")
    if set(fit_ids) & set(prediction_ids):
        raise ValueError("Training and prediction audio identifiers overlap")
    validation = group_validation_indices(labels, groups, args.seed) if args.group else None
    signal = {"duration": args.duration, "rate": args.sample_rate}
    result = classify_audio(
        load_audio_zip(args.train_audio, fit_ids, **signal), labels,
        load_audio_zip(args.predict_audio, prediction_ids, **signal),
        seed=args.seed, epochs=args.epochs, validation_indices=validation,
    )
    result["prediction_ids"] = prediction_ids
    result["probabilities"] = result["probabilities"].tolist()
    _write_training_result(args, result)
    return 0


def _cmd_multiclass_train(args: argparse.Namespace) -> int:
    import numpy as np
    from libs.harness_core.profiler import parse_dirty_numeric
    from studio.multiclass import classify_numeric

    fields = {*args.features, args.id, args.target}
    if len(fields) != len(args.features) + 2:
        raise ValueError("Multiclass features, target and identifier must be distinct")
    train = _read_prediction_rows(args.train, fields)
    test = _read_prediction_rows(args.predict, fields - {args.target})
    labels = [row[args.target] for row in train]
    ids = [row[args.id] for row in test]
    if any(value is None or not value.strip() for value in (*labels, *ids)) or len(set(ids)) != len(ids):
        raise ValueError("Multiclass labels and prediction identifiers must be present, with unique prediction IDs")
    if set(ids) & {row[args.id] for row in train}:
        raise ValueError("Training and prediction row identifiers overlap")

    def numeric(rows):
        matrix = np.full((len(rows), len(args.features)), np.nan)
        for i, row in enumerate(rows):
            for j, field in enumerate(args.features):
                value = row[field]
                if value is None or value.strip().casefold() in {"", "na", "nan"}:
                    continue
                parsed = parse_dirty_numeric(value)
                if parsed is None:
                    raise ValueError(f"Invalid numeric value in feature {field!r} at CSV row {i + 2}")
                matrix[i, j] = parsed
        return matrix

    result = classify_numeric(numeric(train), labels, numeric(test), seed=args.seed)
    result["prediction_ids"] = ids
    result["probabilities"] = result["probabilities"].tolist()
    _write_training_result(args, result)
    return 0


def _cmd_multiclass_histogram(args: argparse.Namespace) -> int:
    import numpy as np
    from studio.multiclass_histogram import classify_histogram, load_numeric_csv

    train, ids, labels = load_numeric_csv(args.train, args.features, args.id, args.target)
    prediction, prediction_ids, _ = load_numeric_csv(args.predict, args.features, args.id)
    if np.intersect1d(ids, prediction_ids, assume_unique=True).size:
        raise ValueError("Training and prediction row identifiers overlap")
    result = classify_histogram(train, labels, prediction, seed=args.seed, rounds=args.rounds, threads=args.threads)
    result["predictions"] = result["predictions"].tolist()
    result["prediction_ids"] = prediction_ids.tolist()
    _write_training_result(args, result)
    return 0


def _cmd_crystal_train(args: argparse.Namespace) -> int:
    from ase.io import read
    from studio.crystal import crystal_feature_sets, predict_crystal_properties

    columns = {*args.targets, args.id, args.geometry}
    if len(columns) != len(args.targets) + 2:
        raise ValueError("Crystal targets, geometry and identifier columns must be distinct")
    train = _read_prediction_rows(args.train, columns)
    prediction = _read_prediction_rows(args.predict, {args.id, args.geometry})
    ids = [row[args.id] for row in prediction]
    if any(not identifier for identifier in ids) or len(set(ids)) != len(ids):
        raise ValueError("Prediction identifiers must be nonempty and unique")

    def paths(manifest, rows):
        if any(not row[args.geometry] for row in rows):
            raise ValueError("Every crystal row must provide a geometry path")
        return [(Path(manifest).parent / row[args.geometry]).resolve() for row in rows]

    fit_paths, predict_paths = paths(args.train, train), paths(args.predict, prediction)
    if set(fit_paths).intersection(predict_paths):
        raise ValueError("Prediction and training cannot reuse the same geometry file")

    def encode(files):
        return crystal_feature_sets(({} for _ in files), (read(path, format=args.format) for path in files))

    labels = [[float(row[target]) for target in args.targets] for row in train]
    result = predict_crystal_properties(encode(fit_paths), labels, encode(predict_paths),
                                        metric=args.metric, seed=args.seed, threads=args.threads)
    result["predictions"] = result["predictions"].tolist()
    result["prediction_ids"] = ids
    result["targets"] = args.targets
    _write_training_result(args, result)
    return 0


def _cmd_large_tabular_train(args: argparse.Namespace) -> int:
    import pandas as pd
    from studio.large_tabular import classify_large

    fields = {*args.features, args.id, args.target}
    if len(fields) != len(args.features) + 2:
        raise ValueError("Features, identifier and target must be distinct")
    train = pd.read_csv(args.train, usecols=fields, dtype={args.id: "string"})
    prediction = pd.read_csv(args.predict, usecols=fields - {args.target}, dtype={args.id: "string"})
    ids, labels = prediction[args.id], train[args.target]
    if ids.isna().any() or ids.duplicated().any() or labels.isna().any() or ids.isin(train[args.id]).any():
        raise ValueError("Expected nonmissing labels and unique prediction IDs disjoint from training")
    result = classify_large(train[args.features], labels, prediction[args.features], seed=args.seed,
                            rounds=args.rounds, threads=args.threads, neural_epochs=args.neural_epochs)
    result["prediction_ids"] = ids.tolist()
    result["probabilities"] = result["probabilities"].tolist()
    _write_training_result(args, result)
    return 0


def _cmd_wide_train(args: argparse.Namespace) -> int:
    import numpy as np
    from scipy.sparse import load_npz
    from studio.wide import classify_wide

    def load_matrix(filename):
        path = Path(filename)
        if path.suffix.lower() == ".npy":
            return np.load(path, allow_pickle=False, mmap_mode="r")
        if path.suffix.lower() == ".npz":
            return load_npz(path)
        raise ValueError("Feature matrices must be NumPy .npy or SciPy sparse .npz files")

    if Path(args.train).samefile(args.predict):
        raise ValueError("Train and predict require independent matrix files")
    label_path = Path(args.labels)
    if label_path.suffix.lower() != ".npy":
        raise ValueError("Labels must be a NumPy .npy vector")
    result = classify_wide(load_matrix(args.train), np.load(label_path, allow_pickle=False),
                           load_matrix(args.predict), seed=args.seed)
    result["probabilities"] = result["probabilities"].tolist()
    _write_training_result(args, result)
    return 0


def _cmd_document_restore(args: argparse.Namespace) -> int:
    import numpy as np
    from PIL import Image
    from studio.restoration import restore_documents

    def page_paths(directory):
        return {p.name: p for p in sorted(Path(directory).iterdir())
                if p.suffix.lower() == ".png" and p.is_file()}

    def images(paths):
        for path in paths:
            with Image.open(path) as image:
                yield np.array(image.convert("L"))

    noisy, clean, prediction = (page_paths(directory) for directory in (
        args.train_noisy, args.train_clean, args.predict
    ))
    if noisy.keys() != clean.keys():
        raise ValueError("Noisy and clean training pages must have matching filenames")
    training_paths = {p.resolve() for sources in (noisy, clean) for p in sources.values()}
    if training_paths.intersection(p.resolve() for p in prediction.values()):
        raise ValueError("Prediction and training cannot use the same image files")
    destination = Path(args.output_directory)
    if destination.exists():
        raise ValueError("Document restoration requires a new output directory")
    outcome = restore_documents(
        images(noisy.values()), images(clean[name] for name in noisy), images(prediction.values()),
        epochs=args.epochs, seed=args.seed,
    )
    destination.mkdir()
    for name, page in zip(prediction, outcome.pop("pages"), strict=True):
        Image.fromarray(np.rint(page * 255).astype(np.uint8)).save(destination / name)
    outcome["prediction_pages"] = list(prediction)
    (destination / "restoration.json").write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n",
                                                    encoding="utf-8")
    _dump_json(outcome, compact=args.json)
    return 0


def _cmd_scarcity(args: argparse.Namespace) -> int:
    from studio.scarcity import ScarcityConfig, run_scarcity_experiment, verify_synthetic_artifact
    from studio.trainer import TrainingConfig

    manifest, rows = _training_snapshot(args)
    training = TrainingConfig.model_validate(_read_config(args.training_config))
    experiment = ScarcityConfig.model_validate(_read_config(args.config))
    if args.verify_run:
        artifact = _read_config(args.verify_run)["synthetic"]
        verify_synthetic_artifact(rows, manifest, training, experiment, artifact)
        _write_training_result(args, {"status": "verified", "synthetic_hash": artifact["hash"]})
    else:
        _write_training_result(args, run_scarcity_experiment(rows, manifest, training, experiment))
    return 0


def _cmd_monitor(args: argparse.Namespace) -> int:
    from studio.monitor import monitor_model

    manifest = SplitManifest.model_validate(_read_config(args.manifest))
    if manifest.dataset != args.name:
        raise CliUsageError("manifest dataset does not match the requested dataset")
    result = monitor_model(_tools_for(args).lake, manifest, _read_config(args.training_run),
                           candidate_version=args.version, drift_threshold=args.psi_threshold,
                           calibration_delta=args.calibration_delta)
    _write_training_result(args, result)
    return 1 if result["status"] == "blocked" else 0


def _cmd_workflow(args: argparse.Namespace) -> int:
    from studio.workflow import Workflow, grade_workflow, run_workflow

    lake = _tools_for(args).lake
    config = Workflow.model_validate(_read_config(args.plan))
    version = args.version if args.version is not None else lake.latest_version(args.name)
    if args.verify_run:
        result = grade_workflow(lake, args.name, version, _read_config(args.verify_run), task=config.objective.task)
        _write_training_result(args, result)
        return 0 if result["complete"] else 1
    result = run_workflow(lake, args.name, version, config)
    _write_training_result(args, result)
    return 0 if result["status"] == "verified" else 1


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
    response = tools.verify_report(args.name, claims, version=args.version)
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


def _cmd_runcard(args: argparse.Namespace) -> int:
    """Print the run card of a stored dataset version (studio/run_card.py).

    The markdown is regenerated from the same stored state that produced the
    ``runcard_v<N>.md`` sidecar, so stdout matches the sidecar byte for byte.
    ``--json`` prints the card dict instead (sorted keys, no timestamps).
    """
    from studio import run_card

    tools = _tools_for(args)
    card = run_card.build_run_card(tools.lake, args.name, args.version)
    if args.json:
        _dump_json(card)
        return 0
    print(run_card.render_markdown(card), end="")
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    """Print what changed between two stored versions (studio/explain.py).

    Deterministic facts only — never causal language: row/column deltas,
    schema deltas, per-column drift distances, flipped gates and added/
    removed findings. ``--json`` prints the report dict instead.
    """
    from studio import explain

    tools = _tools_for(args)
    report = explain.explain(
        tools.lake, args.name, args.from_version, args.to_version
    )
    if args.json:
        _dump_json(report)
        return 0
    print(explain.render_markdown(report), end="")
    return 0


def _cmd_eval_claims(args: argparse.Namespace) -> int:
    """Manage the persistent vetted claims of a dataset (studio/eval_sets.py).

    ``--add`` vets and stores one human-submitted claim (JSON object with
    ``metric`` + ``expected_value``); ``--list`` prints the stored claims and
    their verification status. Claims are re-verified on every save_version
    and flips surface in the save receipt.
    """
    from studio import eval_sets

    tools = _tools_for(args)
    if args.add is not None:
        spec = _parse_json_argument(args.add, "--add")
        if not isinstance(spec, dict) or not isinstance(spec.get("metric"), str):
            raise CliUsageError(
                '--add must be a JSON object like \'{"metric": "mean:x", "expected_value": 4}\''
            )
        claim = eval_sets.add_claim(
            tools.lake, args.name,
            metric=spec["metric"], expected_value=spec.get("expected_value"),
            note=spec.get("note"),
        )
        if args.json:
            _dump_json(claim)
            return 0
        print(
            f"[{claim['status'].upper()}] {claim['metric']} = {claim['expected_value']!r} "
            f"(claim {claim['claim_id']}, vetted on v{claim['vetted_on_version']})"
        )
        return 0
    claims = eval_sets.list_claims(tools.lake, args.name)
    if args.json:
        _dump_json(claims)
        return 0
    if not claims:
        print(f"no stored claims for {args.name} (add one with --add)")
        return 0
    _print_table(
        ["claim_id", "metric", "expected", "status", "vetted_v", "checked_v"],
        [
            [
                claim.get("claim_id"), claim.get("metric"), claim.get("expected_value"),
                claim.get("status"), claim.get("vetted_on_version"),
                claim.get("last_checked_version"),
            ]
            for claim in claims
        ],
    )
    return 0


def _cmd_why(args: argparse.Namespace) -> int:
    """Print the row-fate chain of one row (Wave 2 row-fate index).

    ``why NAME --row ID [--version N]`` answers "which entry/action/params
    moved this row" from the per-dataset row-fate index: the ordered fate
    events with their lineage attribution, plus the row's state at
    ``--version``. Deterministic facts only — no timestamps, no causal
    language beyond the recorded lineage attribution.
    """
    tools = _tools_for(args)
    fate = tools.lake.row_fate(args.name, args.row, version=args.version)
    if args.json:
        _dump_json(fate)
        return 0

    resolved = fate.get("resolved_from")
    if resolved:
        print(
            f"row {args.row!r} = position {resolved['position']} (0-based) of "
            f"v{resolved['version']}, content hash {fate['key'][:16]}"
        )
    key = fate["key"] if fate["key_mode"] == "identifier" else f"{fate['key'][:16]}…"
    print(f"row fate - {fate['dataset']!r} row {key!r}")
    print(f"identity: {fate['identity']}")
    for event in fate["events"]:
        attribution = f"by {event['action_id']}"
        if event["entry_id"]:
            attribution += f" (entry {event['entry_id'][:8]})"
        if event["params"] is not None:
            attribution += f" params {_truncate(json.dumps(event['params'], sort_keys=True), 96)}"
        print(
            f"v{event['version']}  {'present' if event['present'] else 'absent'}  "
            f"count {event['count']}  {attribution}"
        )
    state = fate["state_at_version"]
    print(
        f"state at v{state['version']}: {'present' if state['present'] else 'absent'}"
        f" (count {state['count']})"
    )
    return 0


def _cmd_llm_status(args: argparse.Namespace) -> int:
    from studio.llm import providers

    rows = providers.status()
    if args.json:
        _dump_json(rows, compact=True)
    else:
        _print_table(["provider", "configured", "key", "selected", "model"],
                     [[r["provider"], r["configured"], r["key"], "*" if r["selected"] else "", r["model"]] for r in rows])
        print(f"credentials: {providers.config_dir() / 'credentials.json'} (env vars override)")
    return 0


def _cmd_llm_login(args: argparse.Namespace) -> int:
    from studio.llm import providers

    account_id = args.account_id
    if args.cloudflare_file:
        if args.provider != "cloudflare":
            raise CliUsageError("--cloudflare-file only applies to --provider cloudflare")
        account_id, key = providers.parse_cloudflare_dashboard_file(args.cloudflare_file)
    elif args.key_env:
        key = os.environ.get(args.key_env, "")
        if not key:
            raise CliUsageError(f"environment variable {args.key_env} is empty")
    else:
        # Read from stdin, never argv: argv lands in shell history and process lists.
        import getpass

        key = getpass.getpass(f"{args.provider} API key: ") if sys.stdin.isatty() else sys.stdin.readline()
    providers.save_credentials(args.provider, key, account_id)
    count = len(providers.list_models(args.provider)) if args.verify else None
    print(f"saved {args.provider} credentials" + (f"; {count} chat models available" if count is not None else ""))
    return 0


def _cmd_llm_logout(args: argparse.Namespace) -> int:
    from studio.llm import providers

    print("removed" if providers.forget_credentials(args.provider) else "nothing stored", args.provider)
    return 0


def _cmd_llm_models(args: argparse.Namespace) -> int:
    from studio.llm import providers

    provider, _ = providers.resolve(args.provider)
    models = providers.list_models(provider, search=args.search)
    if args.tools_only:
        models = [m for m in models if m.get("tools")]
    if args.json:
        _dump_json(models, compact=True)
    else:
        _print_table(["model", "tools", "context", "description"],
                     [[m["id"], "yes" if m.get("tools") else "", m.get("context_window") or "", m.get("description", "")[:70]] for m in models])
        print(f"{len(models)} models; pick one with: llm use --provider {provider} --model <model>")
    return 0


def _cmd_llm_use(args: argparse.Namespace) -> int:
    from studio.llm import providers

    providers.select(args.provider, args.model)
    print(f"using {args.provider} / {args.model}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from studio import mcp_server
    from studio.llm.agent import run_agent

    root = getattr(args, "root", None) or os.environ.get(LAKE_ROOT_ENV) or DEFAULT_LAKE_ROOT
    mcp = mcp_server.StudioMCP(root=root, ingest_root=args.ingest_root)

    def show(name: str, arguments: Any) -> None:
        if not args.json:
            print(f"  -> {name} {json.dumps(arguments, default=str)[:160]}", file=sys.stderr)

    result = run_agent(args.question, mcp=mcp, provider=args.provider, model=args.model,
                       allow_writes=args.allow_writes, max_turns=args.max_turns, on_tool=show)
    if args.json:
        _dump_json(result.__dict__, compact=True)
    else:
        print(result.answer)
        print(f"\n[{result.provider}/{result.model} · {len(result.tool_calls)} tool calls · {result.turns} turns]", file=sys.stderr)
    return 0


def _cmd_check_dupes(args: argparse.Namespace) -> int:
    """``studio check --dupes <file>``: standalone layered duplicate-payment scan.

    Raw AP CSV in, clusters/exposure out — no lake registration, no harness
    routing (the engine is the accounting harness's own layered scan via
    studio/dupes.py). Exit 2 follows the check convention: suspected
    duplicate clusters ARE a data problem.
    """
    from studio import dupes

    mapping = _parse_json_argument(args.columns, "--columns")
    if mapping is not None and not isinstance(mapping, dict):
        raise CliUsageError(
            '--columns must be a JSON object like \'{"vendor": "payee", "amount": "amt"}\''
        )
    header, rows = dupes.read_ap_csv(args.dupes)
    report = {"file": str(Path(args.dupes)), **dupes.run_duplicate_scan(header, rows, mapping)}
    if args.json:
        _dump_json(report, compact=True)
    else:
        print(dupes.render_duplicate_report(report), end="")
    return 2 if report["duplicate_cluster_count"] else 0


def _cmd_check(args: argparse.Namespace) -> int:
    from studio.notebook import check

    if getattr(args, "dupes", None):
        return _cmd_check_dupes(args)
    if not args.target:
        raise CliUsageError("--target is required for --file/--name checks (only --dupes omits it)")
    if args.name:
        lake = _tools_for(args).lake
        source: Any = lake.get_rows(args.name)
    else:
        source = args.file
    report = check(source, target=args.target, group=args.group_column, time=args.time_column,
                   name=args.name or Path(args.file).stem)
    if args.json:
        _dump_json(report.to_dict(), compact=True)
    else:
        print(report)
    failing = not report.ok or (args.fail_on == "warning" and any(
        issue["severity"] in ("critical", "warning") for issue in report.issues))
    return 2 if failing else 0  # 2 = data problem, distinct from 1 = usage/runtime error


def _cmd_predict(args: argparse.Namespace) -> int:
    from studio.notebook import TrainedModel

    model = TrainedModel.load(args.model)
    rows = _read_prediction_rows(args.file, set(model.features))
    scores = model.predict(rows)
    column = f"predicted_{model.target}"
    destination = Path(args.output)
    if destination.exists():
        raise CliUsageError(f"{destination} exists; predictions never overwrite a file")
    keep = [name for name in (args.keep or []) if rows and name in rows[0]]
    # The lake's writer is the one CSV writer: it neutralises spreadsheet formulas in kept text.
    DataLake._write_csv(destination, ({**{name: row[name] for name in keep}, column: score}
                                      for row, score in zip(rows, scores)), [*keep, column])
    print(f"wrote {len(rows)} predictions to {destination}")
    return 0


def _cmd_sql(args: argparse.Namespace) -> int:
    result = _tools_for(args).lake.query(args.name, args.query, version=args.version, max_rows=args.max_rows)
    if args.json:
        _dump_json(result, compact=True)
    else:
        _print_table(result["columns"], result["rows"])
        more = " (truncated; raise --max-rows or aggregate)" if result["truncated"] else ""
        print(f"{result['row_count']} row(s) from {result['dataset']} v{result['version']}{more}")
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from studio import mcp_server

    root = getattr(args, "root", None) or os.environ.get(LAKE_ROOT_ENV) or DEFAULT_LAKE_ROOT
    return mcp_server.main(["--root", str(root)])


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def _add_common_flags(parser: argparse.ArgumentParser, *, inherit: bool = False) -> None:
    # Subcommands SUPPRESS their defaults so `cli --root X cmd` keeps the global value.
    parser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS if inherit else False,
        help="machine-readable JSON output (json.dumps) instead of tables",
    )
    parser.add_argument(
        "--root",
        metavar="PATH",
        default=argparse.SUPPRESS if inherit else None,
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
        _add_common_flags(sub_parser, inherit=True)
        return sub_parser

    ingest = leaf("ingest", "register a new dataset in the lake (file / url / rows-json)")
    ingest.add_argument("--name", required=True, metavar="NAME", help="dataset name")
    source = ingest.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", metavar="PATH", help="local csv/tsv/xlsx/zip file")
    source.add_argument("--url", metavar="URL", help="http(s) URL of a csv/tsv/xlsx/zip file")
    source.add_argument("--rows-json", metavar="FILE", help="JSON file with a list of object rows")
    version_mode = ingest.add_mutually_exclusive_group()
    version_mode.add_argument(
        "--replace", action="store_true",
        help="overwrite an existing dataset (FULL RESET: versions, lineage and claims die)",
    )
    version_mode.add_argument(
        "--append", action="store_true",
        help="register the file as the NEXT version of an existing dataset "
             "(auto-drift receipt vN->vN+1; never a reset)",
    )
    ingest.add_argument("--target", metavar="COLUMN", default=None, help="label column (overrides inference; enables leakage screens)")
    ingest.add_argument("--max-rows", type=int, metavar="N", default=None, help="row cap for the loader")
    ingest.add_argument(
        "--dictionary", metavar="FILE", default=None,
        help="import a data dictionary for the new version: CSV (column,description[,role,"
             "do_not_use]), dbt manifest.json (column descriptions + tests as pre-registered "
             "gates), YAML mapping, or JSON",
    )
    ingest.add_argument(
        "--model", metavar="NAME", default=None,
        help="[--dictionary] the dbt manifest model to import (default: the dataset name, or "
             "the single model)",
    )
    ingest.add_argument(
        "--goal", metavar="JSON", default=None,
        help="record the owner's goal contract with the new version, e.g. "
             '\'{"task": "classification", "target": "default", "metric": "PR-AUC", '
             '"constraints": {"do_not_use_columns": ["recoveries"]}}\'',
    )
    ingest.set_defaults(func=_cmd_ingest)

    from studio.warehouse_catalog import add_connect_arguments

    connect = leaf("warehouse-connect", "test a cloud connection, browse data and prepare a warehouse job")
    add_connect_arguments(connect)
    connect.set_defaults(func=_cmd_warehouse_connect)
    warehouse = leaf("warehouse-sync", "materialize a configured warehouse query as a dataset version")
    warehouse.add_argument("job", help="job alias from the operator's warehouse configuration")
    warehouse.add_argument("--config", metavar="FILE", help="warehouse configuration JSON")
    frequency = warehouse.add_mutually_exclusive_group()
    frequency.add_argument("--runs", type=int, default=1)
    frequency.add_argument("--watch", action="store_true", help="refresh repeatedly until interrupted")
    warehouse.add_argument("--interval", type=int, default=60, help="seconds between repeated refreshes")
    warehouse.set_defaults(func=_cmd_warehouse_sync)

    ls = leaf("ls", "list registered datasets")
    ls.set_defaults(func=_cmd_ls)

    dictionary = leaf("dict", "print the data dictionary of a dataset (auto facts + imported user definitions)")
    dictionary.add_argument("name", metavar="NAME")
    dictionary.add_argument(
        "--import", dest="import_file", metavar="FILE", default=None,
        help="import a user data dictionary for the latest version: CSV "
             "(column,description[,role,do_not_use]), dbt manifest.json, YAML or JSON",
    )
    dictionary.add_argument(
        "--model", metavar="NAME", default=None,
        help="[--import] the dbt manifest model to import (default: the dataset name, or the "
             "single model)",
    )
    dictionary.set_defaults(func=_cmd_dict)

    explore_cmd = leaf(
        "explore",
        "orient on a dataset: grain, keys, entity, time span, target signals with leak flags, "
        "missingness, monthly jumps, and the 5 things to look at next",
    )
    explore_cmd.add_argument("name", metavar="NAME")
    explore_cmd.add_argument("--target", metavar="COLUMN", default=None,
                             help="target column (default: the stored/pinned target)")
    explore_cmd.add_argument("--version", type=int, metavar="N", default=None,
                             help="dataset version (default: latest)")
    explore_cmd.set_defaults(func=_cmd_explore)

    rate_by = leaf(
        "rate_by",
        "interrogate the loop: target rate by a feature's quantile bins or levels "
        "(n/share/rate/lift per cell; n<5 suppressed; --time adds rate drift)",
    )
    rate_by.add_argument("name", metavar="NAME")
    rate_by.add_argument("--by", required=True, metavar="COLUMN",
                         help="feature to slice by (numeric -> quantile bins; categorical -> levels)")
    rate_by.add_argument("--target", metavar="COLUMN", default=None,
                         help="label column (default: the stored/pinned target)")
    rate_by.add_argument("--bins", type=int, default=10, metavar="N",
                         help="quantile bins for a numeric --by column (default: 10)")
    rate_by.add_argument("--time", choices=("month", "week", "quarter"), default=None,
                         help="add per-period target-rate drift rows")
    rate_by.add_argument("--version", type=int, metavar="N", default=None,
                         help="dataset version (default: latest)")
    rate_by.set_defaults(func=_cmd_rate_by)

    goal_cmd = leaf(
        "goal",
        "record the owner's intent (CRISP-DM business understanding) with an auto-feasibility "
        "verdict; no flags re-prints the recorded goal",
    )
    goal_cmd.add_argument("name", metavar="NAME")
    goal_cmd.add_argument("--task", choices=("classification", "regression", "forecast",
                                             "understand-only"), default=None,
                          help="the task the owner wants (default: inferred from the target)")
    goal_cmd.add_argument("--target", metavar="COLUMN", default=None,
                          help="the value to predict (default: the stored/pinned target)")
    goal_cmd.add_argument("--metric", metavar="TEXT", default=None,
                          help="the metric the owner cares about (e.g. 'PR-AUC')")
    goal_cmd.add_argument("--objective", metavar="TEXT", default=None,
                          help="the business objective in the owner's own words")
    goal_cmd.add_argument("--success", metavar="TEXT", default=None,
                          help="what success looks like")
    goal_cmd.add_argument("--fairness-column", action="append", metavar="COLUMN", default=None,
                          help="report subgroup metrics for this column (repeatable)")
    goal_cmd.add_argument("--do-not-use", action="append", metavar="COLUMN", default=None,
                          help="exclude this column from baselines (repeatable)")
    goal_cmd.add_argument("--time-budget", metavar="TEXT", default=None,
                          help="constraint: the time budget, in the owner's words")
    goal_cmd.add_argument("--version", type=int, metavar="N", default=None,
                         help="dataset version (default: latest)")
    goal_cmd.set_defaults(func=_cmd_goal)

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
    _add_common_flags(prep, inherit=True)
    prep_sub = prep.add_subparsers(dest="prep_command", metavar="SUBCOMMAND", required=True)

    def prep_leaf(name: str, help_text: str) -> argparse.ArgumentParser:
        sub_parser = prep_sub.add_parser(name, help=help_text, description=help_text)
        _add_common_flags(sub_parser, inherit=True)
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

    split = prep_leaf("split", "create a reproducible training and test split manifest")
    split.add_argument("name", metavar="NAME")
    split.add_argument("--version", type=int, help="dataset version (default: latest)")
    split.add_argument("--target", required=True, metavar="COLUMN")
    split.add_argument("--group-column", metavar="COLUMN")
    split.add_argument("--time-column", metavar="COLUMN")
    split.add_argument("--cutoff", metavar="ISO_TIME", help="first allowed test time")
    split.add_argument("--gap-seconds", type=int, default=0, help="excluded time before the cutoff")
    split.add_argument("--test-fraction", type=float, default=0.2)
    split.add_argument("--seed", type=int, default=0)
    split.add_argument("--output", metavar="FILE", help="create a new JSON manifest file")
    split.set_defaults(func=_cmd_prep_split)

    fit = prep_leaf("fit-imputer", "fit imputation statistics on the manifest's training rows")
    fit.add_argument("name", metavar="NAME")
    fit.add_argument("--manifest", required=True, metavar="FILE")
    fit.add_argument("--columns", nargs="+", required=True, metavar="COLUMN")
    fit.add_argument("--statistic", choices=("mean", "median", "mode"), default="median")
    fit.add_argument("--output", metavar="FILE", help="create a new JSON fit-state file")
    fit.set_defaults(func=_cmd_prep_fit_imputer)

    apply_imputer = prep_leaf("apply-imputer", "apply fitted imputation to one partition")
    apply_imputer.add_argument("name", metavar="NAME")
    apply_imputer.add_argument("--manifest", required=True, metavar="FILE")
    apply_imputer.add_argument("--state", required=True, metavar="FILE")
    apply_imputer.add_argument("--partition", choices=("train", "test"), required=True)
    apply_imputer.add_argument("--output", metavar="FILE", help="create a new JSON rows file")
    apply_imputer.set_defaults(func=_cmd_prep_apply_imputer)

    verify_training = prep_leaf("verify-training", "recompute training preparation evidence")
    verify_training.add_argument("name", metavar="NAME")
    verify_training.add_argument("--manifest", required=True, metavar="FILE")
    verify_training.add_argument("--state", metavar="FILE")
    verify_training.add_argument("--require-imputer", action="store_true")
    verify_training.set_defaults(func=_cmd_prep_verify_training)

    benchmark_imputation = prep_leaf("benchmark-imputation", "compare missing-value reconstruction baselines")
    benchmark_imputation.add_argument("name", metavar="NAME")
    benchmark_imputation.add_argument("--manifest", required=True, metavar="FILE")
    benchmark_imputation.add_argument("--column", required=True)
    benchmark_imputation.add_argument("--categorical", action="store_true")
    benchmark_imputation.add_argument("--strategy", choices=("random", "covariate", "gap"), default="random")
    benchmark_imputation.add_argument("--fraction", type=float, default=.2)
    benchmark_imputation.add_argument("--covariate")
    benchmark_imputation.add_argument("--sentinel", action="append")
    benchmark_imputation.add_argument("--neighbor-graph", metavar="JSON_FILE")
    benchmark_imputation.add_argument("--output", metavar="FILE")
    benchmark_imputation.set_defaults(func=_cmd_benchmark_imputation)

    drift = leaf("drift", "compare schema and data against a reference version "
                           "(exit 1 when any blocker-severity finding failed; warnings never gate)")
    drift.add_argument("name", metavar="NAME")
    drift.add_argument("--reference-version", type=int, required=True)
    drift.add_argument("--version", type=int)
    drift.add_argument("--policy", metavar="JSON_FILE")
    drift.add_argument("--candidate-policy", metavar="JSON_FILE")
    drift.add_argument("--output", metavar="FILE")
    drift.set_defaults(func=_cmd_drift)

    relate = leaf("relate", "join versioned feature tables at each anchor prediction time")
    relate_mode = relate.add_mutually_exclusive_group(required=True)
    relate_mode.add_argument("--plan", metavar="JSON_FILE")
    relate_mode.add_argument("--verify-run", metavar="JSON_FILE")
    relate.add_argument("--register-as", metavar="NAME", help="register a new dataset after replay")
    relate.add_argument("--output", metavar="FILE")
    relate.set_defaults(func=_cmd_relate)

    projection = leaf("project-json", "project a nested JSON record array into tabular data")
    projection.add_argument("--source", required=True, metavar="FILE")
    projection_mode = projection.add_mutually_exclusive_group(required=True)
    projection_mode.add_argument("--plan", metavar="JSON_FILE")
    projection_mode.add_argument("--verify-run", metavar="JSON_FILE")
    projection.add_argument("--register-as", metavar="NAME", help="register a new dataset after replay")
    projection.add_argument("--output", metavar="FILE")
    projection.set_defaults(func=_cmd_project_json)

    forecast = leaf("forecast", "benchmark matched rolling-origin forecasting baselines")
    forecast_mode = forecast.add_mutually_exclusive_group(required=True)
    forecast_mode.add_argument("--plan", metavar="JSON_FILE")
    forecast_mode.add_argument("--verify-run", metavar="JSON_FILE")
    forecast.add_argument("--output", metavar="FILE")
    forecast.set_defaults(func=_cmd_forecast)

    graph = leaf("graph-audit", "audit typed and chronological graph edges from pinned tables")
    graph_mode = graph.add_mutually_exclusive_group(required=True)
    graph_mode.add_argument("--plan", metavar="JSON_FILE")
    graph_mode.add_argument("--verify-run", metavar="JSON_FILE")
    graph.add_argument("--output", metavar="FILE")
    graph.set_defaults(func=_cmd_graph_audit)

    train = leaf("train", "fit or verify a domain-aware classification or regression baseline")
    train.add_argument("name", metavar="NAME")
    train.add_argument("--manifest", required=True, metavar="FILE")
    train_mode = train.add_mutually_exclusive_group(required=True)
    train_mode.add_argument("--config", metavar="JSON_FILE")
    train_mode.add_argument("--verify-run", metavar="JSON_FILE")
    train.add_argument("--output", metavar="FILE")
    train.set_defaults(func=_cmd_train)

    text_train = leaf("text-train", "select a multiclass text model and predict CSV rows")
    text_train.add_argument("--train", required=True, metavar="CSV")
    text_train.add_argument("--predict", required=True, metavar="CSV")
    text_train.add_argument("--text-column", required=True)
    text_train.add_argument("--target", required=True)
    text_train.add_argument("--id", required=True)
    text_train.add_argument("--seed", type=int, default=42)
    text_train.add_argument("--max-features", type=int, default=100_000)
    text_train.add_argument("--metric", choices=["log_loss", "roc_auc"], default="log_loss")
    text_train.add_argument("--output", metavar="FILE")
    text_train.set_defaults(func=_cmd_text_train)

    normalize_text = leaf("normalize-text", "learn written-to-spoken normalization from token CSVs")
    normalize_text.add_argument("--train", required=True, metavar="CSV_OR_ZIP")
    normalize_text.add_argument("--predict", required=True, metavar="CSV_OR_ZIP")
    normalize_text.add_argument("--language", choices=["en", "ru"], required=True)
    normalize_text.add_argument("--output", required=True, metavar="JSONL")
    normalize_text.set_defaults(func=_cmd_normalize_text)

    multilabel = leaf("text-multilabel-train", "select a sparse classifier for overlapping binary text labels")
    multilabel.add_argument("--train", required=True, metavar="CSV")
    multilabel.add_argument("--predict", required=True, metavar="CSV")
    multilabel.add_argument("--text-column", required=True)
    multilabel.add_argument("--id", required=True)
    multilabel.add_argument("--labels", nargs="+", required=True)
    multilabel.add_argument("--hash-features", type=int, default=131072)
    multilabel.add_argument("--seed", type=int, default=42)
    multilabel.add_argument("--output", metavar="FILE")
    multilabel.set_defaults(func=_cmd_text_multilabel_train)

    image_train = leaf("image-train", "select an image classifier from labeled ZIP images")
    image_train.add_argument("--train-labels", required=True, metavar="CSV")
    image_train.add_argument("--train-images", required=True, metavar="ZIP")
    image_train.add_argument("--predict-ids", required=True, metavar="CSV")
    image_train.add_argument("--predict-images", required=True, metavar="ZIP")
    image_train.add_argument("--target", required=True)
    image_train.add_argument("--id", required=True)
    image_train.add_argument("--encoder", choices=["standard", "efficientnet-b0"], default="standard",
                             help="efficientnet-b0 uses pretrained features and log-loss model selection")
    image_train.add_argument("--metric", choices=["log_loss", "roc_auc"], default="log_loss")
    image_train.add_argument("--seed", type=int, default=42)
    image_train.add_argument("--size", type=int, default=32)
    image_train.add_argument("--epochs", type=int, default=5)
    image_train.add_argument("--horizontal-flip", action="store_true")
    image_train.add_argument("--output", metavar="FILE")
    image_train.set_defaults(func=_cmd_image_train)

    audio_train = leaf("audio-train", "select an audio classifier from labeled WAV archives")
    audio_train.add_argument("--train-labels", required=True, metavar="CSV")
    audio_train.add_argument("--train-audio", required=True, metavar="ZIP")
    audio_train.add_argument("--predict-ids", required=True, metavar="CSV")
    audio_train.add_argument("--predict-audio", required=True, metavar="ZIP")
    audio_train.add_argument("--id", required=True)
    audio_train.add_argument("--target", required=True)
    audio_train.add_argument("--group", help="Training CSV source recording or speaker column")
    audio_train.add_argument("--duration", type=float, default=1.0)
    audio_train.add_argument("--sample-rate", type=int, default=16000)
    audio_train.add_argument("--seed", type=int, default=42)
    audio_train.add_argument("--epochs", type=int, default=5)
    audio_train.add_argument("--output", metavar="FILE")
    audio_train.set_defaults(func=_cmd_audio_train)

    multiclass = leaf("multiclass-train", "select a probabilistic classifier for numerical CSV features")
    multiclass.add_argument("--train", required=True, metavar="CSV")
    multiclass.add_argument("--predict", required=True, metavar="CSV")
    multiclass.add_argument("--id", required=True)
    multiclass.add_argument("--target", required=True)
    multiclass.add_argument("--features", nargs="+", required=True)
    multiclass.add_argument("--seed", type=int, default=42)
    multiclass.add_argument("--output", metavar="FILE")
    multiclass.set_defaults(func=_cmd_multiclass_train)

    histogram = leaf("multiclass-histogram", "train a histogram classifier for large numeric CSV tables")
    histogram.add_argument("--train", required=True, metavar="CSV")
    histogram.add_argument("--predict", required=True, metavar="CSV")
    histogram.add_argument("--id", required=True)
    histogram.add_argument("--target", required=True)
    histogram.add_argument("--features", nargs="+", required=True)
    histogram.add_argument("--seed", type=int, default=42)
    histogram.add_argument("--rounds", type=int, default=180)
    histogram.add_argument("--threads", type=int, default=2)
    histogram.add_argument("--output", metavar="FILE")
    histogram.set_defaults(func=_cmd_multiclass_histogram)

    crystal = leaf("crystal-train", "predict numerical properties from periodic crystal structures")
    crystal.add_argument("--train", required=True, metavar="CSV")
    crystal.add_argument("--predict", required=True, metavar="CSV")
    crystal.add_argument("--id", default="id")
    crystal.add_argument("--geometry", default="geometry")
    crystal.add_argument("--targets", nargs="+", required=True)
    crystal.add_argument("--format", help="ASE input format, inferred from filenames by default")
    crystal.add_argument("--metric", choices=["mae", "rmsle"], default="mae")
    crystal.add_argument("--threads", type=int, default=2)
    crystal.add_argument("--seed", type=int, default=42)
    crystal.add_argument("--output", metavar="FILE")
    crystal.set_defaults(func=_cmd_crystal_train)

    large = leaf("large-tabular-train", "select a binary classifier for large mixed-type CSV tables")
    large.add_argument("--train", required=True, metavar="CSV")
    large.add_argument("--predict", required=True, metavar="CSV")
    large.add_argument("--id", required=True)
    large.add_argument("--target", required=True)
    large.add_argument("--features", nargs="+", required=True)
    large.add_argument("--rounds", type=int, default=600)
    large.add_argument("--neural-epochs", type=int, default=0)
    large.add_argument("--threads", type=int, default=2)
    large.add_argument("--seed", type=int, default=42)
    large.add_argument("--output", metavar="FILE")
    large.set_defaults(func=_cmd_large_tabular_train)

    wide = leaf("wide-train", "select a binary classifier for dense or sparse numeric feature matrices")
    wide.add_argument("--train", required=True, metavar="MATRIX")
    wide.add_argument("--labels", required=True, metavar="NPY")
    wide.add_argument("--predict", required=True, metavar="MATRIX")
    wide.add_argument("--seed", type=int, default=42)
    wide.add_argument("--output", metavar="FILE")
    wide.set_defaults(func=_cmd_wide_train)

    restoration = leaf("document-restore", "restore grayscale PNGs from labeled noisy/clean image pairs")
    restoration.add_argument("--train-noisy", required=True, metavar="DIRECTORY")
    restoration.add_argument("--train-clean", required=True, metavar="DIRECTORY")
    restoration.add_argument("--predict", required=True, metavar="DIRECTORY")
    restoration.add_argument("--output-directory", required=True, metavar="DIRECTORY")
    restoration.add_argument("--epochs", type=int, default=5)
    restoration.add_argument("--seed", type=int, default=42)
    restoration.set_defaults(func=_cmd_document_restore)

    scarcity = leaf("scarcity", "compare training-only augmentation or scarce-label baselines")
    scarcity.add_argument("name", metavar="NAME")
    scarcity.add_argument("--manifest", required=True, metavar="FILE")
    scarcity.add_argument("--training-config", required=True, metavar="JSON_FILE")
    scarcity.add_argument("--config", required=True, metavar="JSON_FILE")
    scarcity.add_argument("--verify-run", metavar="JSON_FILE")
    scarcity.add_argument("--output", metavar="FILE")
    scarcity.set_defaults(func=_cmd_scarcity)

    monitor = leaf("monitor", "replay a fitted model on a later version and check drift")
    monitor.add_argument("name", metavar="NAME")
    monitor.add_argument("--manifest", required=True, metavar="FILE")
    monitor.add_argument("--training-run", required=True, metavar="FILE")
    monitor.add_argument("--version", type=int, required=True)
    monitor.add_argument("--psi-threshold", type=float, default=.25)
    monitor.add_argument("--calibration-delta", type=float, default=.05)
    monitor.add_argument("--output", metavar="FILE")
    monitor.set_defaults(func=_cmd_monitor)

    workflow = leaf("workflow", "execute and grade a bounded typed analysis plan")
    workflow.add_argument("name", metavar="NAME")
    workflow.add_argument("--version", type=int)
    workflow.add_argument("--plan", required=True, metavar="JSON_FILE")
    workflow.add_argument("--verify-run", metavar="JSON_FILE")
    workflow.add_argument("--output", metavar="FILE")
    workflow.set_defaults(func=_cmd_workflow)

    lineage = leaf("lineage", "print the transformation lineage of a dataset")
    lineage.add_argument("name", metavar="NAME")
    lineage.set_defaults(func=_cmd_lineage)

    chart = leaf("chart", "build a Vega-Lite chart for a dataset (JSON to stdout)")
    chart.add_argument("name", metavar="NAME")
    chart.add_argument("kind", metavar="KIND", help="histogram|bar|time_series|scatter|box|correlation|missingness|feature_vs_target|compare|agg_time_series|profile_dashboard")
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
    verify.add_argument(
        "--version",
        type=int,
        metavar="N",
        default=None,
        help="verify claims against this stored version (default: latest)",
    )
    verify.set_defaults(func=_cmd_verify)

    runcard = leaf("runcard", "print the run card (markdown) of a stored dataset version")
    runcard.add_argument("name", metavar="NAME")
    runcard.add_argument(
        "--version",
        type=int,
        metavar="N",
        default=None,
        help="dataset version (default: latest)",
    )
    runcard.set_defaults(func=_cmd_runcard)

    explain_cmd = leaf(
        "explain",
        "explain what changed between two stored versions (deterministic facts only)",
    )
    explain_cmd.add_argument("name", metavar="NAME")
    explain_cmd.add_argument(
        "--from",
        dest="from_version",
        type=int,
        required=True,
        metavar="vN",
        help="the earlier (reference) version",
    )
    explain_cmd.add_argument(
        "--to",
        dest="to_version",
        type=int,
        required=True,
        metavar="vM",
        help="the later (candidate) version",
    )
    explain_cmd.set_defaults(func=_cmd_explain)

    eval_claims = leaf(
        "eval-claims",
        "manage persistent vetted claims re-verified on every save (dbt-eval pattern)",
    )
    eval_claims.add_argument("name", metavar="NAME")
    eval_claims_mode = eval_claims.add_mutually_exclusive_group(required=True)
    eval_claims_mode.add_argument(
        "--add",
        metavar="JSON",
        help='claim spec object, e.g. \'{"metric": "mean:x", "expected_value": 4}\'',
    )
    eval_claims_mode.add_argument(
        "--list",
        action="store_true",
        help="print the stored claims and their verification status",
    )
    eval_claims.set_defaults(func=_cmd_eval_claims)

    why = leaf(
        "why",
        "print the row-fate chain of one row: which lineage entry/action/params moved it",
    )
    why.add_argument("name", metavar="NAME")
    why.add_argument(
        "--row",
        required=True,
        metavar="ID",
        help=(
            "the identifier column's stored value; with no identifier column: a 0-based "
            "content-order position in --version (default: latest) or a content-hash key"
        ),
    )
    why.add_argument(
        "--version",
        type=int,
        metavar="N",
        default=None,
        help="version for position lookup and the reported state (default: latest)",
    )
    why.set_defaults(func=_cmd_why)

    gate = leaf("check", "leakage / fairness / split gate for a CSV or lake dataset; exit 2 when it must not be modelled")
    where = gate.add_mutually_exclusive_group(required=True)
    where.add_argument("--file", help="CSV/TSV/ZIP file to check")
    where.add_argument("--name", help="lake dataset to check")
    where.add_argument(
        "--dupes",
        metavar="CSV",
        help="raw AP file to screen for duplicate payments (layered exact + fuzzy scan, no lake registration)",
    )
    gate.add_argument("--target", default=None, help="label column (required for --file/--name; unused with --dupes)")
    gate.add_argument("--group-column", default=None)
    gate.add_argument("--time-column", default=None)
    gate.add_argument(
        "--columns",
        metavar="JSON",
        default=None,
        help="[--dupes] explicit column mapping object with vendor/amount/invoice/date roles",
    )
    gate.add_argument("--fail-on", choices=("blocker", "warning"), default="blocker",
                      help="blocker: fail on leaks/protected attributes/blocker gates (default); warning: also on warnings")
    gate.set_defaults(func=_cmd_check)

    predict = leaf("predict", "score a CSV with a model saved by studio.fit(...).save(path)")
    predict.add_argument("--model", required=True, help="model JSON from TrainedModel.save")
    predict.add_argument("--file", required=True, help="CSV with the model's feature columns")
    predict.add_argument("--output", required=True, help="new CSV to write (never overwritten)")
    predict.add_argument("--keep", action="append", help="input column to copy into the output (e.g. an id)")
    predict.set_defaults(func=_cmd_predict)

    sql = leaf("sql", "run a read-only SQL SELECT over a dataset (table `data`), fast on millions of rows")
    sql.add_argument("name")
    sql.add_argument("query", help="e.g. \"SELECT channel, AVG(amount) FROM data GROUP BY 1\"")
    sql.add_argument("--version", type=int, default=None)
    sql.add_argument("--max-rows", type=int, default=200)
    sql.set_defaults(func=_cmd_sql)

    mcp = leaf("mcp", "launch the stdio MCP server (newline-delimited JSON-RPC 2.0)")
    mcp.set_defaults(func=_cmd_mcp)

    from studio.llm.providers import PROVIDERS

    llm = sub.add_parser("llm", help="connect Cloudflare / OpenAI / Claude API keys and pick a model")
    _add_common_flags(llm, inherit=True)
    llm_sub = llm.add_subparsers(dest="llm_command", metavar="SUBCOMMAND", required=True)

    def llm_leaf(name: str, help_text: str) -> argparse.ArgumentParser:
        sub_parser = llm_sub.add_parser(name, help=help_text, description=help_text)
        _add_common_flags(sub_parser, inherit=True)
        return sub_parser

    llm_leaf("status", "show which providers have credentials and the selected model").set_defaults(func=_cmd_llm_status)
    login = llm_leaf("login", "store an API key (read from stdin / prompt, never from argv)")
    login.add_argument("--provider", required=True, choices=PROVIDERS)
    login.add_argument("--account-id", default=None, help="Cloudflare account id")
    login.add_argument("--key-env", default=None, metavar="VAR", help="read the key from this environment variable")
    login.add_argument("--cloudflare-file", default=None, metavar="PATH",
                       help="text copied from Cloudflare's 'token created' page (Account ID + Your API Token)")
    login.add_argument("--no-verify", dest="verify", action="store_false", help="skip the model-list check")
    login.set_defaults(func=_cmd_llm_login)
    logout = llm_leaf("logout", "delete a provider's stored key")
    logout.add_argument("--provider", required=True, choices=PROVIDERS)
    logout.set_defaults(func=_cmd_llm_logout)
    models = llm_leaf("models", "list the chat models your key can use")
    models.add_argument("--provider", default=None, choices=PROVIDERS)
    models.add_argument("--search", default=None)
    models.add_argument("--tools-only", action="store_true", help="only models that support tool calling")
    models.set_defaults(func=_cmd_llm_models)
    use = llm_leaf("use", "choose the provider and model `ask` uses")
    use.add_argument("--provider", required=True, choices=PROVIDERS)
    use.add_argument("--model", required=True)
    use.set_defaults(func=_cmd_llm_use)

    ask = leaf("ask", "ask the AI data scientist; it runs Studio tools on your lake and answers")
    ask.add_argument("question")
    ask.add_argument("--provider", default=None, choices=PROVIDERS)
    ask.add_argument("--model", default=None)
    ask.add_argument("--allow-writes", action="store_true", help="let the agent ingest data and apply prep actions")
    ask.add_argument("--max-turns", type=int, default=20)
    ask.add_argument("--ingest-root", default=None, help="folder the agent may ingest files from (default: cwd)")
    ask.set_defaults(func=_cmd_ask)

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
