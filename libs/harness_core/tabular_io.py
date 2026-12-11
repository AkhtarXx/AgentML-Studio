"""Download and parse tabular inputs shared by Studio and benchmarks."""

from __future__ import annotations

import csv
import io
import os
import time
import urllib.request
import zipfile
from typing import Any, Iterator

from libs.harness_core import xlsx_reader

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


def _resolve_header(
    fields: list[str], has_header: bool | None, synthetic_header: str | None
) -> tuple[bool, list[str]]:
    """Shared csv/xlsx header sniffing: returns (has_header, header)."""
    if has_header is None:
        has_header = any(not _looks_numeric(field) for field in fields)
    if has_header:
        return has_header, fields
    if synthetic_header and synthetic_header != "auto":
        return has_header, [field.strip() for field in synthetic_header.split(",")]
    return has_header, [f"col_{i + 1}" for i in range(len(fields))]


def _row_dict(header: list[str] | None, vals: list[str]) -> dict[str, Any]:
    if header:
        if len(vals) > len(header):  # ragged: join overflow into last col
            vals = vals[: len(header) - 1] + [" ".join(v for v in vals[len(header) - 1:] if v.strip())]
        return {h: (v if v.strip() != "" else None) for h, v in zip(header, vals)}
    return {f"col_{i + 1}": v for i, v in enumerate(vals)}


def _xlsx_iter_rows(
    path: str, sheet: str | int | None, has_header: bool | None, synthetic_header: str | None
) -> tuple[list[str], Iterator[dict[str, Any]], str]:
    """Stream one .xlsx worksheet through the SAME row/header contract as the csv path.

    The reader yields canonical cell strings (see libs/harness_core/xlsx_reader),
    so header sniffing, ``synthetic_header`` and ``_row_dict`` semantics are
    byte-identical to a csv of the same content — the datalake ingests sheets
    with zero changes.
    """
    _, row_iter, member = xlsx_reader.iter_sheet_rows(path, sheet=sheet)
    first = next(row_iter, None)
    if first is None:
        return [], iter(()), member  # explicitly selected empty sheet
    resolved, header = _resolve_header([field.strip() for field in first], has_header, synthetic_header)

    def rows() -> Iterator[dict[str, Any]]:
        try:
            if not resolved:
                yield _row_dict(header, first)  # first row is DATA without a header
            for row in row_iter:
                yield _row_dict(header, row)
        finally:
            row_iter.close()

    return header, rows(), member


def iter_rows(
    path: str,
    delimiter: str | None = None,
    has_header: bool | None = None,
    synthetic_header: str | None = None,
    sheet: str | int | None = None,
) -> tuple[list[str], Iterator[dict[str, Any]], str]:
    """Stream a csv/tsv/whitespace file (or zip of one) or an .xlsx worksheet as dict rows.

    Same sniffing rules as :func:`load_rows`. Returns ``(header, rows, member_name)``;
    the file closes when ``rows`` is exhausted or garbage-collected.

    .xlsx (OOXML spreadsheet) workbooks: parsed by the pure-stdlib reader
    (libs/harness_core/xlsx_reader — shared strings, inline strings, dates,
    booleans, merged cells, empty-sheet skipping). ``sheet`` selects the
    worksheet by name or 1-based index; the default is the first sheet WITH
    data (the member string notes skipped empty sheets). The csv path is
    untouched for non-spreadsheet files, including zips of csvs.
    """
    if xlsx_reader.is_xlsx(path):
        return _xlsx_iter_rows(path, sheet, has_header, synthetic_header)
    stream, member = _open_maybe_zip(path)
    first = next((line.rstrip("\r\n") for line in stream if line.strip()), None)
    if first is None:
        stream.close()
        return [], iter(()), member
    if delimiter is None:
        if "\t" in first and first.count("\t") >= max(first.count(","), 1) - 1:
            delimiter = "\t"
        if delimiter is None and "," in first:
            delimiter = ","
        if delimiter is None:
            delimiter = " "  # whitespace mode
    ws = delimiter == " "

    def split_line(line: str) -> list[str]:
        return line.split() if ws else next(csv.reader([line], delimiter=delimiter))

    fields = [f.strip() for f in split_line(first)]
    has_header, header = _resolve_header(fields, has_header, synthetic_header)

    def rows() -> Iterator[dict[str, Any]]:
        try:
            if not has_header:
                yield _row_dict(header, split_line(first))  # first line is DATA without a header
            for line in stream:
                line = line.strip() if ws else line
                if line.strip():
                    yield _row_dict(header, split_line(line))
        finally:
            stream.close()

    return header, rows(), member


def load_rows(
    path: str,
    max_rows: int = DEFAULT_MAX_ROWS,
    delimiter: str | None = None,
    has_header: bool | None = None,
    synthetic_header: str | None = None,
    sheet: str | int | None = None,
) -> tuple[list[dict[str, Any]], int, str]:
    """Load a csv/tsv/whitespace file (or zip of one) or an .xlsx worksheet into a list of dict rows.

    - delimiter: None = sniff (comma > tab > whitespace; ignored for .xlsx)
    - has_header: None = sniff (first row non-numeric => header)
    - synthetic_header: "auto" (or None when has_header=False) => col_1..col_N; else comma-joined names
    - sheet: .xlsx worksheet by name or 1-based index (default: first sheet with data)
    - max_rows: hard cap on RETURNED rows; total rows seen are counted and returned.
    Returns (rows, total_rows_seen, member_name).
    """
    _, stream, member = iter_rows(path, delimiter, has_header, synthetic_header, sheet)
    rows: list[dict[str, Any]] = []
    total = 0
    for row in stream:
        total += 1
        if len(rows) < max_rows:
            rows.append(row)
    return rows, total, member
