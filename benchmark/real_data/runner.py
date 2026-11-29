"""Real-dataset validation runner for the Multi-Industry Harness.

Shared infrastructure for the REAL-DATA validation round: downloads real
public datasets (UCI / GitHub / data portals — no API keys), parses them
with the stdlib (NO pandas in this project), runs them through the full
harness pipeline (profile -> route -> gates -> findings -> directive),
and records timings + outcomes for honest capability measurement.

Run from the repo root so `services.*` / `libs.*` imports resolve.

MEASUREMENT ONLY: this runner must never be used to mutate harness state.
"""
from __future__ import annotations

import csv
import io
import json
import os
import time
import urllib.request
import zipfile
from typing import Any

DEFAULT_MAX_ROWS = 100_000
USER_AGENT = "Mozilla/5.0 (harness-real-data-validation)"


def download(
    url: str,
    local_path: str,
    timeout: int = 300,
    max_bytes: int | None = None,
    check_url: Any = None,
) -> str:
    """Download a file to local_path (creates parent dirs). Returns local_path.

    ``check_url(url)`` (optional) must raise for a disallowed URL; it runs on the
    first URL and on every redirect target. ``max_bytes`` caps the download.
    """
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    handlers = []
    if check_url is not None:
        check_url(url)

        class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
                check_url(newurl)
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        handlers.append(_CheckedRedirect())
    opener = urllib.request.build_opener(*handlers)

    import http.client

    last_err: Exception | None = None
    retries = 3
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        written = 0
        try:
            with opener.open(req, timeout=timeout) as resp, open(local_path, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    written += len(chunk)
                    if max_bytes is not None and written > max_bytes:
                        raise ValueError(f"download from {url!r} exceeds the {max_bytes}-byte limit")
                    out.write(chunk)
            return local_path
        except (http.client.IncompleteRead, ConnectionError, TimeoutError) as exc:
            # Transient truncation (UCI/portals intermittently cut the stream):
            # retry with backoff. Partial files are removed before retrying.
            last_err = exc
            if os.path.exists(local_path):
                os.remove(local_path)
            if attempt < retries:
                time.sleep(2 * attempt)
                continue
            raise
        except BaseException:
            if os.path.exists(local_path):
                os.remove(local_path)
            raise
    raise RuntimeError(f"download failed after {retries} attempts: {last_err}")


def _open_maybe_zip(path: str) -> tuple[io.TextIOWrapper, str]:
    """Open path; if it's a zip, open the main csv/txt/data member. Returns (text_stream, member_name).

    Handles ONE level of nested zips (UCI ships e.g. bank.zip -> bank-additional.zip ->
    bank-additional-full.csv; a flat reader reported "no csv member").
    """
    if zipfile.is_zipfile(path):
        zf = zipfile.ZipFile(path)
        members = [m for m in zf.namelist() if m.lower().endswith((".csv", ".txt", ".data", ".tsv"))]
        if not members:
            inner_zips = [m for m in zf.namelist() if m.lower().endswith(".zip")]
            if inner_zips:
                inner_name = max(inner_zips, key=lambda m: zf.getinfo(m).file_size)
                inner_bytes = zf.read(inner_name)
                inner_zf = zipfile.ZipFile(io.BytesIO(inner_bytes))
                inner_members = [
                    m for m in inner_zf.namelist() if m.lower().endswith((".csv", ".txt", ".data", ".tsv"))
                ]
                if not inner_members:
                    raise ValueError(
                        f"zip {path}: nested zip {inner_name} has no csv/txt/data member: {inner_zf.namelist()}"
                    )
                inner_csv = [m for m in inner_members if m.lower().endswith(".csv")]
                chosen_inner = max(inner_csv or inner_members, key=lambda m: inner_zf.getinfo(m).file_size)
                return (
                    io.TextIOWrapper(inner_zf.open(chosen_inner), encoding="utf-8", errors="replace"),
                    f"{inner_name}!{chosen_inner}",
                )
            raise ValueError(f"zip {path} has no csv/txt/data member: {zf.namelist()}")
        csv_members = [m for m in members if m.lower().endswith(".csv")]
        chosen = max(csv_members or members, key=lambda m: zf.getinfo(m).file_size)
        return io.TextIOWrapper(zf.open(chosen), encoding="utf-8", errors="replace"), chosen
    return open(path, "r", encoding="utf-8", errors="replace"), os.path.basename(path)


def _looks_numeric(tok: str) -> bool:
    tok = tok.strip()
    if not tok:
        return True
    try:
        float(tok.replace(",", ""))
        return True
    except ValueError:
        return False


def _row_dict(header: list[str] | None, vals: list[str]) -> dict[str, Any]:
    if header:
        if len(vals) > len(header):  # ragged: join overflow into last col
            vals = vals[: len(header) - 1] + [" ".join(v for v in vals[len(header) - 1:] if v.strip())]
        return {h: (v if v.strip() != "" else None) for h, v in zip(header, vals)}
    return {f"col_{i + 1}": v for i, v in enumerate(vals)}


def load_rows(
    path: str,
    max_rows: int = DEFAULT_MAX_ROWS,
    delimiter: str | None = None,
    has_header: bool | None = None,
    synthetic_header: str | None = None,
) -> tuple[list[dict[str, Any]], int, str]:
    """Load a csv/tsv/whitespace file (or zip of one) into a list of dict rows.

    - delimiter: None = sniff (comma > tab > whitespace)
    - has_header: None = sniff (first row non-numeric => header)
    - synthetic_header: "auto" (or None when has_header=False) => col_1..col_N; else comma-joined names
    - max_rows: hard cap on RETURNED rows; total rows seen are counted and returned.
    Returns (rows, total_rows_seen, member_name).
    """
    stream, member = _open_maybe_zip(path)
    rows: list[dict[str, Any]] = []
    total = 0
    try:
        first = stream.readline().rstrip("\r\n")
        while first.strip() == "":  # skip leading blank lines
            first = stream.readline().rstrip("\r\n")
        if delimiter is None:
            if "\t" in first and first.count("\t") >= max(first.count(","), 1) - 1 and "\t" in first:
                delimiter = "\t"
            if delimiter is None and "," in first:
                delimiter = ","
            if delimiter is None:
                delimiter = " "  # whitespace mode
        ws = delimiter == " "

        def split_line(line: str) -> list[str]:
            return line.split() if ws else next(csv.reader([line], delimiter=delimiter))

        fields = [f.strip() for f in split_line(first)]
        if has_header is None:
            has_header = any(not _looks_numeric(f) for f in fields)
        if has_header:
            header = fields
        elif synthetic_header and synthetic_header != "auto":
            header = [f.strip() for f in synthetic_header.split(",")]
        else:
            header = [f"col_{i + 1}" for i in range(len(fields))]

        def emit(line: str) -> None:
            nonlocal total
            total += 1
            if len(rows) < max_rows:
                rows.append(_row_dict(header, split_line(line)))

        if not has_header:
            emit(first)  # first line is DATA when no header exists
        for line in stream:
            line = line.strip() if ws else line
            if not line:
                continue
            emit(line)
    finally:
        stream.close()
    return rows, total, member


def run_harness(dataset_name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run the full orchestrator pipeline on real rows. Returns a measurement dict.

    Passes ALL rows: profiling sees everything; the orchestrator's internal
    max_rows guard (10k) truncates findings input and records it in metadata.
    """
    from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest

    orch = HarnessOrchestrator()
    t0 = time.perf_counter()
    resp = orch.orchestrate(OrchestrationRequest(dataset_name=dataset_name, rows=rows))
    elapsed = time.perf_counter() - t0
    payload = resp.primary_harness
    profile = payload.dataset_profile
    meta = getattr(profile, "metadata", None) or {}
    return {
        "dataset_name": dataset_name,
        "rows_submitted": len(rows),
        "seconds": round(elapsed, 3),
        "routed_industry": getattr(payload.industry, "value", str(payload.industry)),
        "routing_decision_industry": getattr(
            resp.routing_decision.primary_industry, "value", str(resp.routing_decision.primary_industry)
        ),
        "sub_domain": payload.sub_domain,
        "confidence": round(float(profile.confidence), 3),
        "row_count_in_profile": profile.row_count,
        "column_count": profile.column_count,
        "findings_rows_used": meta.get("sample_rows_truncated_to"),
        "gate_results_total": len(payload.gate_results),
        "gate_failures": [
            {
                "gate_id": g.gate_id,
                "severity": g.severity,
                "details": (g.details or "")[:300],
                "columns": list(g.affected_columns)[:12],
            }
            for g in payload.gate_results
            if not g.passed
        ],
        "findings": [
            {
                "finding_id": f.finding_id,
                "severity": f.severity,
                "title": f.title,
                "metric": f.metric_name,
                "value": str(f.metric_value)[:160],
            }
            for f in payload.real_data_findings
        ],
        "what_to_ignore_matched": sorted(
            {c for fg in payload.what_to_ignore for c in fg.matched_columns}
        ),
        "agent_checklist_items": len(getattr(payload, "agent_checklist", []) or []),
    }


def run_full(
    dataset_name: str,
    url: str,
    local_path: str,
    expected_industry: str,
    expected_notes: list[str] | None = None,
    delimiter: str | None = None,
    has_header: bool | None = None,
    synthetic_header: str | None = None,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """Download -> load -> run harness in one call. Returns a combined measurement dict."""
    download(url, local_path)
    rows, total, member = load_rows(
        local_path,
        max_rows=max_rows,
        delimiter=delimiter,
        has_header=has_header,
        synthetic_header=synthetic_header,
    )
    result = run_harness(dataset_name, rows)
    result.update(
        {
            "source_url": url,
            "local_path": local_path,
            "member_file": member,
            "rows_seen": total,
            "rows_used": len(rows),
            "expected_industry": expected_industry,
            "expected_notes": expected_notes or [],
        }
    )
    return result


def save_json(path: str, obj: Any) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    return path


if __name__ == "__main__":
    print("runner.py is a shared library — import its functions; see SWARM round 4 instructions.")
