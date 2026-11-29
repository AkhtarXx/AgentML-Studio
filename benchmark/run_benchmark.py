"""Aggregate swarm benchmark results into a consolidated Markdown report.

Usage (paths resolve relative to this file, so it can run from anywhere):

    python benchmark/run_benchmark.py                 # write benchmark/BENCHMARK_REPORT.md
    python benchmark/run_benchmark.py --check         # also enforce quality gates (exit 1 on failure)
    python benchmark/run_benchmark.py --check --min-routing 0.95 --min-recall 0.80

Aggregates every ``benchmark/results/*.json`` produced by the swarm agents,
skipping missing or unparseable files gracefully (partial results are fine while
domain agents are still running). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCHMARK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCHMARK_DIR / "results"
DEFAULT_REPORT_PATH = BENCHMARK_DIR / "BENCHMARK_REPORT.md"

DEFAULT_MIN_ROUTING = 0.95
DEFAULT_MIN_RECALL = 0.80

# Tolerated key aliases so per-agent result files stay interchangeable.
_DATASET_KEYS = ("datasets", "dataset_count", "dataset_total")
_ASSERTION_KEYS = ("assertions", "assertion_count", "assertion_total")
_PASS_KEYS = ("pass", "passed", "pass_count", "tests_passed")
_XFAIL_KEYS = ("xfail", "xfails", "expected_failures")
_ROUTING_KEYS = ("routing", "routing_accuracy")
_SUBDOMAIN_KEYS = ("sub_domain", "sub_domain_accuracy", "subdomain")
_RECALL_KEYS = ("flaw_detection_recall", "flaw_recall", "detection_recall", "recall")


def _first(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if 0.0 <= result <= 1.0 else None


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item is not None]


def load_result_files() -> tuple[list[tuple[Path, dict[str, Any]]], list[tuple[str, str]]]:
    """Return (valid_results, skipped_files_with_reason)."""
    valid: list[tuple[Path, dict[str, Any]]] = []
    skipped: list[tuple[str, str]] = []
    if not RESULTS_DIR.is_dir():
        return valid, skipped
    for path in sorted(RESULTS_DIR.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            # Covers json.JSONDecodeError AND UnicodeDecodeError (e.g. UTF-16 files
            # written by Windows tools) — skip unparseable files gracefully.
            skipped.append((path.name, f"unparseable JSON ({exc})"))
            continue
        if not isinstance(raw, dict):
            skipped.append((path.name, "top-level JSON is not an object"))
            continue
        domain = raw.get("domain")
        if not isinstance(domain, str) or not domain.strip():
            skipped.append((path.name, "missing 'domain' field"))
            continue
        valid.append((path, raw))
    return valid, skipped


def domain_row(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize one agent result file into a flat row."""
    totals = raw.get("totals") if isinstance(raw.get("totals"), dict) else {}
    accuracy = raw.get("accuracy") if isinstance(raw.get("accuracy"), dict) else {}
    datasets = _as_int(_first(totals, _DATASET_KEYS) or _first(raw, _DATASET_KEYS))
    if datasets == 0 and isinstance(raw.get("datasets"), list):
        datasets = len(raw["datasets"])
    return {
        "domain": str(raw.get("domain", "unknown")),
        "agent": str(raw.get("agent", "")),
        "datasets": datasets,
        "assertions": _as_int(_first(totals, _ASSERTION_KEYS) or _first(raw, _ASSERTION_KEYS)),
        "passed": _as_int(_first(totals, _PASS_KEYS) or _first(raw, _PASS_KEYS)),
        "xfail": _as_int(_first(totals, _XFAIL_KEYS) or _first(raw, _XFAIL_KEYS)),
        "routing": _as_float(_first(accuracy, _ROUTING_KEYS)),
        "sub_domain": _as_float(_first(accuracy, _SUBDOMAIN_KEYS)),
        "recall": _as_float(_first(accuracy, _RECALL_KEYS)),
    }


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def build_report(
    entries: list[tuple[Path, dict[str, Any]]],
    skipped: list[tuple[str, str]],
) -> str:
    """Render the consolidated Markdown report."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    # Keep (row, raw) pairs together through sorting so narrative sections are
    # always attributed to the correct domain even if filenames diverge.
    pairs = sorted(
        ((domain_row(raw), raw) for _, raw in entries),
        key=lambda pair: pair[0]["domain"],
    )
    rows = [pair[0] for pair in pairs]

    total_datasets = sum(r["datasets"] for r in rows)
    total_assertions = sum(r["assertions"] for r in rows)
    total_passed = sum(r["passed"] for r in rows)
    total_xfail = sum(r["xfail"] for r in rows)

    routing_vals = [r["routing"] for r in rows if r["routing"] is not None]
    subdomain_vals = [r["sub_domain"] for r in rows if r["sub_domain"] is not None]
    recall_vals = [r["recall"] for r in rows if r["recall"] is not None]
    routing_avg = _mean(routing_vals)
    subdomain_avg = _mean(subdomain_vals)
    recall_avg = _mean(recall_vals)

    lines: list[str] = [
        "# SOTA Harness Swarm - Consolidated Benchmark Report",
        "",
        f"_Generated {now} by `benchmark/run_benchmark.py`._",
        "",
        f"- Result files aggregated: **{len(rows)}** (skipped: {len(skipped)})",
        f"- Total datasets benchmarked: **{total_datasets}**",
        f"- Total reported assertions: **{total_assertions}**",
        f"- Total reported passed: **{total_passed}** | xfail: **{total_xfail}**",
        "",
        "## Totals per domain",
        "",
        "| Domain | Datasets | Assertions | Passed | XFail | Routing acc. | Sub-domain acc. | Flaw recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['domain']} | {r['datasets']} | {r['assertions']} | {r['passed']} "
            f"| {r['xfail']} | {_fmt(r['routing'])} | {_fmt(r['sub_domain'])} | {_fmt(r['recall'])} |"
        )
    lines += [
        f"| **GRAND TOTAL** | **{total_datasets}** | **{total_assertions}** | "
        f"**{total_passed}** | **{total_xfail}** | {_fmt(routing_avg)} | {_fmt(subdomain_avg)} "
        f"| {_fmt(recall_avg)} |",
        "",
        "## Accuracy averages",
        "",
        f"- **Routing accuracy**: {_fmt(routing_avg)} (mean across {len(routing_vals)} reporting domain(s))",
        f"- **Sub-domain accuracy**: {_fmt(subdomain_avg)} (mean across {len(subdomain_vals)} reporting domain(s))",
        f"- **Flaw-detection recall**: {_fmt(recall_avg)} (mean across {len(recall_vals)} reporting domain(s))",
        "",
    ]

    if skipped:
        lines += ["## Skipped result files", ""]
        lines += [f"- `{name}`: {reason}" for name, reason in skipped]
        lines.append("")

    # ---- Consolidated narrative sections (deduplicated across agents) ----
    bug_sections: list[str] = []
    request_items: list[str] = []
    gap_items: list[str] = []
    rec_items: list[str] = []
    for r, raw in pairs:
        domain = r["domain"]
        bugs = raw.get("bugs_fixed")
        if isinstance(bugs, list) and bugs:
            bug_sections.append(f"**{domain}**")
            for bug in bugs:
                if isinstance(bug, dict):
                    bug_sections.append(
                        f"- `{bug.get('file', '?')}`: {bug.get('description', bug)}"
                    )
                else:
                    bug_sections.append(f"- {bug}")
        for item in _as_str_list(raw.get("core_change_requests")):
            request_items.append(f"[{domain}] {item}")
        for item in _as_str_list(raw.get("remaining_gaps")):
            gap_items.append(f"[{domain}] {item}")
        for item in _as_str_list(raw.get("sota_recommendations")):
            rec_items.append(f"[{domain}] {item}")

    lines += ["## Consolidated bugs fixed", ""]
    lines += bug_sections or ["_(none reported)_"]
    lines.append("")
    lines += ["## Consolidated core change requests", ""]
    lines += [f"- {item}" for item in request_items] or ["_(none reported)_"]
    lines.append("")
    lines += ["## Remaining gaps", ""]
    lines += [f"- {item}" for item in gap_items] or ["_(none reported)_"]
    lines.append("")
    lines += ["## SOTA recommendations", ""]
    lines += [f"- {item}" for item in rec_items] or ["_(none reported)_"]
    lines.append("")

    # ---- Per-domain dataset inventory (compact) ----
    lines += ["## Dataset inventory", ""]
    for r, raw in pairs:
        datasets = raw.get("datasets")
        if not isinstance(datasets, list):
            continue
        lines += [f"### {r['domain']} ({len(datasets)} datasets)", ""]
        for ds in datasets:
            if not isinstance(ds, dict):
                continue
            detected = ds.get("detected")
            flag = "x" if detected else " "
            lines.append(
                f"- [{flag}] **{ds.get('name', '?')}** — modeled_after: "
                f"{ds.get('modeled_after', '?')} | flaw: {ds.get('flaw_injected', 'none')} "
                f"| expected: {ds.get('expected_detection', '?')}"
            )
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate swarm benchmark results.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if overall routing accuracy or flaw-detection recall is below threshold.",
    )
    parser.add_argument(
        "--min-routing",
        type=float,
        default=DEFAULT_MIN_ROUTING,
        help=f"Minimum acceptable overall routing accuracy (default {DEFAULT_MIN_ROUTING}).",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=DEFAULT_MIN_RECALL,
        help=f"Minimum acceptable overall flaw-detection recall (default {DEFAULT_MIN_RECALL}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Report path (default {DEFAULT_REPORT_PATH}).",
    )
    args = parser.parse_args(argv)

    entries, skipped = load_result_files()
    report = build_report(entries, skipped)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(
        f"Wrote {args.output} "
        f"({len(entries)} domain result file(s) aggregated, {len(skipped)} skipped)"
    )

    if args.check:
        if not entries:
            print("CHECK FAILED: no valid result files found under benchmark/results/.")
            return 1
        rows = [domain_row(raw) for _, raw in entries]
        routing_vals = [r["routing"] for r in rows if r["routing"] is not None]
        recall_vals = [r["recall"] for r in rows if r["recall"] is not None]
        failures: list[str] = []
        routing_avg = _mean(routing_vals)
        recall_avg = _mean(recall_vals)
        if not routing_vals:
            failures.append("no domain reported a routing accuracy; cannot verify the gate")
        elif routing_avg is not None and routing_avg < args.min_routing:
            failures.append(f"overall routing accuracy {routing_avg:.3f} < {args.min_routing:.2f}")
        if not recall_vals:
            failures.append("no domain reported a flaw-detection recall; cannot verify the gate")
        elif recall_avg is not None and recall_avg < args.min_recall:
            failures.append(f"overall flaw-detection recall {recall_avg:.3f} < {args.min_recall:.2f}")
        if failures:
            for failure in failures:
                print(f"CHECK FAILED: {failure}")
            return 1
        print(
            f"CHECK PASSED: routing {_fmt(routing_avg)} >= {args.min_routing:.2f}, "
            f"recall {_fmt(recall_avg)} >= {args.min_recall:.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
