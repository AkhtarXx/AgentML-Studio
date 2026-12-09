"""Operator console that keeps one authenticated warehouse connection open."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from studio.warehouse import WarehouseJob, _read_rows, load_job, sync_job
from studio.warehouse_catalog import _connection_job, add_source_arguments, catalog_action, open_catalog
from studio.workflow import Workflow, grade_workflow, run_workflow


class _CommandParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _parser(provider):
    parser = _CommandParser(prog="warehouse", add_help=False)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("check", "catalogs", "schemas", "tables", "describe", "preview", "setup"):
        command = commands.add_parser(action, add_help=False)
        command.set_defaults(provider=provider)
        add_source_arguments(command)
    query = commands.add_parser("query", add_help=False, help="preview a single SELECT from a SQL file")
    query.add_argument("file", type=Path)
    query.add_argument("--limit", type=int, default=10)
    sync = commands.add_parser("sync", add_help=False, help="refresh a job with the active connection")
    sync.add_argument("config", type=Path)
    sync.add_argument("job")
    profile = commands.add_parser("profile", add_help=False, help="show the Studio data dictionary")
    profile.add_argument("dataset")
    workflow = commands.add_parser("workflow", add_help=False, help="run or independently verify a Studio workflow")
    workflow.add_argument("dataset")
    workflow.add_argument("--plan", type=Path, required=True)
    workflow.add_argument("--version", type=int)
    workflow.add_argument("--output", type=Path)
    workflow.add_argument("--verify-run", type=Path)
    return parser


def _workspace_command(args, catalog, connection_job, lake_factory):
    if args.action in {"check", "catalogs", "schemas", "tables", "describe", "preview", "setup"}:
        return catalog_action(args, catalog, connection_job, lake_factory)
    if args.action == "query":
        if not 1 <= args.limit <= 100:
            raise ValueError("Query preview limit must be between 1 and 100")
        query = WarehouseJob.model_validate({
            **connection_job.model_dump(), "sql": args.file.read_text(encoding="utf-8-sig"),
            "max_rows": args.limit,
        })
        return _read_rows(query, lambda _: catalog.connection, allow_empty=True)
    lake = lake_factory()
    if args.action == "sync":
        job = load_job(args.config, args.job)
        if (job.provider, job.connection_env, job.browser_connection) != (
            connection_job.provider, connection_job.connection_env, connection_job.browser_connection,
        ):
            raise ValueError("This job uses a different connection than the active session")
        return sync_job(lake, args.job, job, read_rows=lambda: _read_rows(job, lambda _: catalog.connection))
    if args.action == "profile":
        return lake.dictionary(args.dataset).model_dump(mode="json")
    version = args.version if args.version is not None else lake.latest_version(args.dataset)
    plan = Workflow.model_validate_json(args.plan.read_text(encoding="utf-8-sig"))
    if args.verify_run:
        receipt = json.loads(args.verify_run.read_text(encoding="utf-8-sig"))
        result = grade_workflow(lake, args.dataset, version, receipt, task=plan.objective.task)
        complete = result["complete"]
    else:
        result = run_workflow(lake, args.dataset, version, plan)
        complete = result["status"] == "verified"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    if not complete:
        raise ValueError(f"Workflow verification incomplete for {args.dataset} v{version}")
    return {"dataset": args.dataset, "version": version, "status": "verified"}


def _prompt():
    while True:
        try:
            yield input("warehouse> ")
        except EOFError:
            return


def warehouse_console(args, lake_factory, emit):
    """Use one driver connection for exploration, import, refresh and verification."""
    parser = _parser(args.provider)
    if args.commands:
        commands = args.commands.read_text(encoding="utf-8-sig").splitlines()
    else:
        args.interactive = True
        commands = _prompt()
    connection_job = _connection_job(args)
    with open_catalog(connection_job) as catalog:
        emit(catalog.check())
        if not args.commands:
            print("Type help for command formats or exit to close the connection.")
        for line in commands:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line in {"exit", "quit"}:
                break
            if line == "help":
                print("check | catalogs | schemas --catalog NAME | tables --catalog NAME --schema NAME\n"
                      "describe --catalog NAME --schema NAME --table NAME\n"
                      "preview --catalog NAME --schema NAME --table NAME [--limit 10]\n"
                      "setup --interactive --dataset NAME --output FILE [--import]\n"
                      "setup --sql-file SQL --dataset NAME --output FILE [--import]\n"
                      "query SQL_FILE [--limit 10] | sync JOB_FILE JOB | profile DATASET\n"
                      "workflow DATASET --plan PLAN [--version N] [--output FILE | --verify-run FILE]")
                continue
            try:
                command = parser.parse_args(shlex.split(line))
                if args.commands and getattr(command, "interactive", False):
                    raise ValueError("Scripted sessions require explicit source options")
                emit(_workspace_command(command, catalog, connection_job, lake_factory))
            except (ValueError, OSError) as exc:
                if args.commands:
                    raise
                print(f"error: {exc}", file=sys.stderr)
    return 0
