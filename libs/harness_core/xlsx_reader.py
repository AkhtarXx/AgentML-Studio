"""Pure-stdlib .xlsx (OOXML spreadsheet) reader — zipfile + xml.etree.ElementTree.

WHY THIS MODULE EXISTS (the evidence)
-------------------------------------
R5 — Data Engineering Senior review, Item 6 "Excel-first ingestion as a
market wedge" (docs/research/2026-practitioner-research/expert-reviews/
R5_data_engineering_senior.md): report 03 F17 quantifies the persona —
"someone manually exports from SAP, pastes it into Excel … That is the
entire stack", at "60 to 100 hours a month conservatively"; F18 documents
the 40-sheet workbook as the central hub; F19 the zero-SQL stakeholder.
The platform previously accepted csv/tsv/txt/zip only, making that entire
persona invisible. The review explicitly asks for a stdlib ``zipfile`` +
``ElementTree`` reader (mirroring exporters.py's no-pyaml stance — no
openpyxl in product code) with the real edge cases handled: date serials,
merged cells, sheet->dataset naming, and 40-sheet sprawl. The harness side
that makes this valuable already exists: ``parse_dirty_numeric`` handles
``$1,200`` / ``(500)`` / ``50%`` and ``_store_version`` auto-runs the full
harness on every registered sheet.

WHAT IT PARSES
--------------
An .xlsx is a zip of XML parts. This reader uses exactly the four parts the
spec requires: ``[Content_Types].xml`` (package map + spreadsheetml check),
``xl/workbook.xml`` (sheet list in order; ``workbookPr date1904``), its
relationships part ``xl/_rels/workbook.xml.rels`` (r:id -> worksheet
member), ``xl/sharedStrings.xml`` (shared string table, rich-text runs
concatenated) and the ``xl/worksheets/sheetN.xml`` parts (rows streamed).
Supporting parts: ``xl/styles.xml`` (numFmt id -> format code, cellXfs
style records) when present.

HONEST VALUE POLICY (cells)
---------------------------
* numbers — the stored double, canonicalised: integral values render
  without a decimal point (``1200.0`` -> ``"1200"``), all other floats via
  ``repr``. Display formats (currency masks, percent, grouping) are NOT
  materialised — Excel keeps them as style metadata, and the profiler's
  ``parse_dirty_numeric`` already coerces text like ``"$1,200"`` when the
  value was stored as text.
* strings — shared strings (``t="s"``), inline strings (``t="inlineStr"``)
  and formula string results (``t="str"``), verbatim.
* booleans (``t="b"``) — ``"true"`` / ``"false"`` (the lake's canonical
  boolean literals).
* errors (``t="e"``) — the literal (``"#DIV/0!"`` etc.) kept as text.
* dates — a numeric cell whose STYLE resolves to a date numFmt is
  converted via the Excel serial convention:
    - 1900 system (default): serial 1 = 1900-01-01 .. serial 59 =
      1900-02-28 (base 1899-12-31); serial 60 is Excel's FICTITIOUS
      1900-02-29 (the 1900-leap-year bug — 1900 was not a leap year).
      It has no Gregorian date, so it is kept as the raw number "60"
      (documented, never fabricated); serial >= 61 (base 1899-12-30).
      Serials < 1 (time-only cells) stay raw numbers.
    - 1904 system (``workbookPr date1904="1"``): base 1904-01-01, no
      leap bug; serial 0 = 1904-01-01.
  A serial with a zero time-of-day renders as an ISO DATE
  (``"2024-01-01"``), otherwise an ISO DATETIME (``"2024-01-01T12:00:00"``).
  Time-of-day is rounded to milliseconds (Excel's clock resolution) so
  float representation noise cannot leak into the value. The VALUE decides
  the rendering, never the display mask.
* MERGED CELLS — documented policy: the value stays at the ANCHOR (the
  top-left cell of the merge range); every other cell of the range is
  forced EMPTY, even if the XML carries stray values there. Spread is
  never fabricated. A merge range larger than 1,048,576 cells (or a sheet
  whose total merged coverage exceeds that) is refused as a merge bomb.
* EMPTY SHEETS — sheets with no data rows are skipped, with an honest note
  in the member string (e.g. ``book.xlsx!Ledger (2 empty sheets skipped:
  Cover, Notes)``); a workbook with no data in any sheet is refused.
* UNKNOWN FORMATS — a numeric cell whose style cannot be resolved (no
  styles.xml, style index out of range, custom numFmtId without a format
  code, or the locale-dependent builtin ids 23-36) is NOT converted to a
  date: the raw serial is kept. Locale-dependent builtin formats are
  deliberately not interpreted.

SECURITY (an .xlsx IS a zip of untrusted XML)
---------------------------------------------
* member names are validated up front: duplicates refused, absolute /
  drive-letter / backslash / ``..``-traversal names refused (OOXML package
  members are clean relative POSIX paths);
* size caps: per-member and total UNCOMPRESSED caps (declared sizes checked
  at open; actual read bytes counted against the member cap so lying zip
  headers cannot smuggle a decompression bomb past the check);
* DTDs / ENTITY declarations refused in every part — ECMA-376 forbids
  them, and ElementTree expands internal entities (billion-laughs);
* no extraction to disk, ever: every part is parsed from bounded streams
  (``ZipFile.open``), sheets row-by-row via ``ElementTree.iterparse``.

DETERMINISM
-----------
The reader is a pure function of the file's bytes: sheet order is the
workbook.xml order, row order is the sheet XML order, cell placement is
reference- or sequence-derived, and the only string forms are the
canonical ones above. The same file therefore yields byte-identical
datasets on every run.
"""
from __future__ import annotations

import math
import os
import posixpath
import re
import zipfile
from datetime import datetime, timedelta
from typing import Any, Iterator, NamedTuple
from xml.etree import ElementTree as ET

__all__ = [
    "XLSX_MAX_MEMBER_BYTES",
    "XLSX_MAX_TOTAL_BYTES",
    "is_xlsx",
    "iter_sheet_rows",
    "iter_workbook",
    "list_sheets",
    "sheet_dataset_name",
    "sheet_dataset_names",
]

#: Per-member uncompressed byte cap. A single workbook part larger than the
#: platform's whole download cap (datalake.MAX_DOWNLOAD_BYTES = 500 MiB) is a
#: decompression bomb or far outside the studio's ingest profile.
XLSX_MAX_MEMBER_BYTES = 512 * 1024 * 1024

#: Total uncompressed byte cap across all members (bounds zip-of-many-members
#: bombs while still admitting a realistic 40-sheet workbook comfortably).
XLSX_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024

#: Sanity cap on one merge range / one sheet's total merged coverage
#: (1,048,576 cells = one full modern Excel column). Real merges are tiny;
#: a full-grid merge range is a covered-set memory bomb.
MAX_MERGE_CELLS = 1_048_576

#: Built-in number-format ids that are ALWAYS dates/times (ECMA-376 18.8.30).
#: Ids 23-36 are locale-dependent and deliberately NOT interpreted (see module
#: docstring: unknown formats keep the raw serial).
_BUILTIN_DATE_FMT_IDS = frozenset(range(14, 23)) | {45, 46, 47}

#: Built-in ids 0..49 are fixed by the spec; anything else is a custom format
#: whose code must come from styles.xml.
_BUILTIN_KNOWN_IDS = frozenset(range(50))

#: DTD/ENTITY markers that never appear in an ECMA-376 part (they would enable
#: entity-expansion attacks; ElementTree expands internal DTD entities).
_FORBIDDEN_DECL_MARKERS = (b"<!DOCTYPE", b"<!ENTITY")

#: Excel's own grid limits (XFD / 2^20 rows); refs beyond them are corrupt.
_MAX_COL_INDEX = 16_384
_MAX_ROW_INDEX = 1_048_576

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_OFFICE_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_CONTENT_TYPES_MEMBER = "[Content_Types].xml"
_DEFAULT_WORKBOOK_MEMBER = "xl/workbook.xml"

_CELL_REF_RE = re.compile(r"^([A-Za-z]{1,3})([1-9][0-9]{0,6})$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_READ_CHUNK = 1 << 16


def _local(tag: str) -> str:
    """Local name of a (possibly namespace-qualified) ElementTree tag."""
    return tag.rsplit("}", 1)[-1]


def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
    """First direct child with the given local tag name (namespace-agnostic)."""
    for child in elem:
        if _local(child.tag) == name:
            return child
    return None


def _iter_descendants(elem: ET.Element, name: str) -> Iterator[ET.Element]:
    for node in elem.iter():
        if node is not elem and _local(node.tag) == name:
            yield node


def _rel_id(elem: ET.Element) -> str | None:
    """The r:id relationship attribute of an element (namespace-agnostic)."""
    for key, value in elem.attrib.items():
        if _local(key) == "id" and key.startswith("{"):
            uri = key[1:].split("}", 1)[0]
            if uri == _OFFICE_REL_NS or uri.endswith("/relationships"):
                return value
    return None


# ------------------------------------------------------------------ guarded zip access


class _GuardedStream:
    """Byte-counting, DTD-refusing wrapper over a zip member stream.

    ``ElementTree.iterparse`` pulls bytes through ``read``; the wrapper keeps
    the ACTUAL decompressed byte count below the member cap (defence in depth
    against zip headers that lie about their uncompressed size) and refuses
    DTD / ENTITY declarations mid-stream before any expansion can happen.
    """

    def __init__(self, stream: Any, cap: int, member: str) -> None:
        self._stream = stream
        self._cap = cap
        self._member = member
        self._count = 0
        self._tail = b""

    def read(self, size: int = -1) -> bytes:
        try:
            chunk = self._stream.read(size)
        except zipfile.BadZipFile as exc:
            raise ValueError(f"corrupt zip member {self._member!r}: {exc}") from exc
        if not chunk:
            return chunk
        self._count += len(chunk)
        if self._count > self._cap:
            raise ValueError(
                f"refusing xlsx member {self._member!r}: decompressed size exceeds the "
                f"{self._cap}-byte member cap (zip headers lied about file_size)"
            )
        window = self._tail + chunk
        for marker in _FORBIDDEN_DECL_MARKERS:
            if marker in window:
                raise ValueError(
                    f"refusing xlsx member {self._member!r}: DTD/ENTITY declarations are "
                    "not allowed in OOXML parts (entity-expansion protection)"
                )
        self._tail = window[-(max(len(m) for m in _FORBIDDEN_DECL_MARKERS) - 1):]
        return chunk

    def close(self) -> None:
        self._stream.close()


def _read_member(zf: zipfile.ZipFile, member: str) -> bytes:
    """Read one member fully, bounded by the member cap, refusing DTDs."""
    try:
        info = zf.getinfo(member)
    except KeyError:
        raise ValueError(f"xlsx member {member!r} is missing") from None
    if info.file_size > XLSX_MAX_MEMBER_BYTES:
        raise ValueError(
            f"refusing xlsx member {member!r}: declared size {info.file_size} exceeds "
            f"the {XLSX_MAX_MEMBER_BYTES}-byte member cap"
        )
    chunks: list[bytes] = []
    total = 0
    with zf.open(member) as stream:
        while True:
            try:
                chunk = stream.read(_READ_CHUNK)
            except zipfile.BadZipFile as exc:
                raise ValueError(f"corrupt zip member {member!r}: {exc}") from exc
            if not chunk:
                break
            total += len(chunk)
            if total > XLSX_MAX_MEMBER_BYTES:
                raise ValueError(
                    f"refusing xlsx member {member!r}: decompressed size exceeds the "
                    f"{XLSX_MAX_MEMBER_BYTES}-byte member cap"
                )
            chunks.append(chunk)
    data = b"".join(chunks)
    for marker in _FORBIDDEN_DECL_MARKERS:
        if marker in data:
            raise ValueError(
                f"refusing xlsx member {member!r}: DTD/ENTITY declarations are not "
                "allowed in OOXML parts (entity-expansion protection)"
            )
    return data


def _check_member_names(zf: zipfile.ZipFile, path: str) -> None:
    """Refuse duplicate and path-unsafe member names, and oversize packages."""
    seen: set[str] = set()
    total = 0
    for info in zf.infolist():
        name = info.filename
        if name in seen:
            raise ValueError(f"refusing xlsx {path!r}: duplicate member name {name!r}")
        seen.add(name)
        parts = name.replace("\\", "/").split("/")
        if (
            not name
            or name.startswith("/")
            or "\\" in name
            or _DRIVE_RE.match(name)
            or ".." in parts
        ):
            raise ValueError(
                f"refusing xlsx {path!r}: unsafe member name {name!r} "
                "(OOXML package members must be clean relative paths)"
            )
        if info.file_size > XLSX_MAX_MEMBER_BYTES:
            raise ValueError(
                f"refusing xlsx {path!r}: member {name!r} declares {info.file_size} "
                f"bytes, over the {XLSX_MAX_MEMBER_BYTES}-byte member cap"
            )
        total += info.file_size
    if total > XLSX_MAX_TOTAL_BYTES:
        raise ValueError(
            f"refusing xlsx {path!r}: members declare {total} uncompressed bytes "
            f"in total, over the {XLSX_MAX_TOTAL_BYTES}-byte cap"
        )


# ------------------------------------------------------------------ XML helpers


def _parse_xml(data: bytes, member: str) -> ET.Element:
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f"corrupt XML in xlsx member {member!r}: {exc}") from exc


def _resolve_target(base_dir: str, target: str) -> str:
    """Resolve a relationship target against the rels part's directory."""
    if target.startswith("/"):
        return posixpath.normpath(target[1:])
    return posixpath.normpath(posixpath.join(base_dir, target))


def _rels_of(zf: zipfile.ZipFile, part: str) -> dict[str, str]:
    """{rId -> resolved member name} for one part's relationships (internal targets only)."""
    base_dir = posixpath.dirname(part)
    rels_member = posixpath.join(base_dir, "_rels", posixpath.basename(part) + ".rels")
    names = set(zf.namelist())
    if rels_member not in names:
        return {}
    root = _parse_xml(_read_member(zf, rels_member), rels_member)
    resolved: dict[str, str] = {}
    for rel in _iter_descendants(root, "Relationship"):
        if (rel.get("TargetMode") or "").lower() == "external":
            continue
        target = rel.get("Target") or ""
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", target):
            continue  # external URI, not a package member
        rid = rel.get("Id")
        rel_type = rel.get("Type") or ""
        if rid and target:
            resolved[rid] = _resolve_target(base_dir, target)
    return resolved


# ------------------------------------------------------------------ workbook structure


class _SheetRef(NamedTuple):
    name: str
    member: str | None


class _Workbook(NamedTuple):
    path: str
    zf: zipfile.ZipFile
    sheets: list[_SheetRef]
    date1904: bool
    shared: list[str]
    fmt_codes: dict[int, str]
    xf_numfmt: list[int]

    def member_base(self) -> str:
        return f"{os.path.basename(self.path)}"


class _SheetScan(NamedTuple):
    ref: _SheetRef
    covered: frozenset[tuple[int, int]]
    has_data: bool


def is_xlsx(path: str) -> bool:
    """True when ``path`` is an OOXML spreadsheet package (zip + spreadsheetml content type).

    Content-based: extension-agnostic (an .xlsx renamed .bin still parses; a
    csv zip is not mistaken for one). Guard violations (caps, DTDs) propagate
    as ValueError rather than misrouting the file to the csv-zip reader.
    """
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            if _CONTENT_TYPES_MEMBER not in zf.namelist():
                return False
            content = _read_member(zf, _CONTENT_TYPES_MEMBER)
    except zipfile.BadZipFile:
        return False
    return b"spreadsheetml" in content


def _open_workbook(path: str) -> _Workbook:
    """Open and fully validate an xlsx package (see module docstring: security)."""
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{path!r} is not a readable zip archive: {exc}") from exc
    _check_member_names(zf, path)
    names = set(zf.namelist())
    content = _read_member(zf, _CONTENT_TYPES_MEMBER)
    if b"spreadsheetml" not in content:
        raise ValueError(
            f"refusing {path!r}: [Content_Types].xml declares no spreadsheetml content type "
            "(not an OOXML spreadsheet workbook)"
        )
    workbook_member = (
        _DEFAULT_WORKBOOK_MEMBER
        if _DEFAULT_WORKBOOK_MEMBER in names
        else _locate_workbook(zf, names)
    )
    if workbook_member is None:
        raise ValueError(f"refusing {path!r}: no workbook part (xl/workbook.xml) found")
    wb_root = _parse_xml(_read_member(zf, workbook_member), workbook_member)
    sheets_elem = _find_child(wb_root, "sheets")
    if sheets_elem is None:
        raise ValueError(f"refusing {path!r}: workbook has no <sheets> element")

    date1904 = False
    pr = _find_child(wb_root, "workbookPr")
    if pr is not None and (pr.get("date1904") or "").lower() in ("1", "true"):
        date1904 = True

    rels = _rels_of(zf, workbook_member)
    sheets: list[_SheetRef] = []
    names_list = zf.namelist()
    for ordinal, sheet_elem in enumerate(_iter_descendants(sheets_elem, "sheet"), 1):
        name = sheet_elem.get("name") or f"Sheet{ordinal}"
        rid = _rel_id(sheet_elem)
        member = rels.get(rid) if rid else None
        if member is not None and (member not in names_list or member in (".", "")):
            member = None
        sheets.append(_SheetRef(name, member))

    shared: list[str] = []
    shared_member = _find_rel_target(rels, "xl/sharedStrings.xml", names)
    if shared_member is not None:
        shared = _load_shared_strings(zf, shared_member)

    fmt_codes: dict[int, str] = {}
    xf_numfmt: list[int] = []
    styles_member = _find_rel_target(rels, "xl/styles.xml", names)
    if styles_member is not None:
        fmt_codes, xf_numfmt = _load_styles(zf, styles_member)

    return _Workbook(path, zf, sheets, date1904, shared, fmt_codes, xf_numfmt)


def _locate_workbook(zf: zipfile.ZipFile, names: set[str]) -> str | None:
    """Package-level fallback: find the workbook via ``_rels/.rels`` (officeDocument rel)."""
    root_rels = _rels_of(zf, "")
    for target in root_rels.values():
        if target in names:
            return target
    return None


def _find_rel_target(rels: dict[str, str], conventional: str, names: set[str]) -> str | None:
    """Locate a support part: conventional member name first, then any rel target present."""
    if conventional in names:
        return conventional
    for target in rels.values():
        if target in names:
            return target
    return None


def _load_shared_strings(zf: zipfile.ZipFile, member: str) -> list[str]:
    """The shared string table, index-ordered; rich-text runs concatenated, phonetic hints excluded."""
    root = _parse_xml(_read_member(zf, member), member)
    table: list[str] = []
    for si in _iter_descendants(root, "si"):
        table.append(_rich_text(si))
    return table


def _rich_text(si: ET.Element) -> str:
    parts: list[str] = []

    def walk(elem: ET.Element) -> None:
        for child in elem:
            name = _local(child.tag)
            if name == "t":
                parts.append(child.text or "")
            elif name == "r":
                walk(child)
            elif name == "rPh":
                continue  # phonetic hint text is pronunciation metadata, not cell data
            else:
                walk(child)

    walk(si)
    return "".join(parts)


def _load_styles(zf: zipfile.ZipFile, member: str) -> tuple[dict[int, str], list[int]]:
    """(custom numFmtId -> format code, per-style numFmtId list from cellXfs)."""
    root = _parse_xml(_read_member(zf, member), member)
    fmt_codes: dict[int, str] = {}
    for numfmt in _iter_descendants(root, "numFmt"):
        try:
            fmt_codes[int(numfmt.get("numFmtId"))] = numfmt.get("formatCode") or ""
        except (TypeError, ValueError):
            continue  # corrupt numFmt entry: skip it, the style stays "unknown"
    xf_numfmt: list[int] = []
    cellxfs = next(_iter_descendants(root, "cellXfs"), None)
    if cellxfs is not None:
        for xf in cellxfs:
            if _local(xf.tag) != "xf":
                continue
            try:
                xf_numfmt.append(int(xf.get("numFmtId") or 0))
            except (TypeError, ValueError):
                xf_numfmt.append(0)
    return fmt_codes, xf_numfmt


# ------------------------------------------------------------------ formats and serials


def _is_date_format_code(code: str) -> bool:
    """True when a custom format code is a date/time format (after removing literals)."""
    cleaned = re.sub(r'"[^"]*"', "", code)  # quoted literals "USD"
    cleaned = re.sub(r"\\.", "", cleaned)  # escaped chars \- \  \,
    cleaned = re.sub(r"\[[^\]]*\]", "", cleaned)  # [Red] colors / [h] elapsed markers
    cleaned = re.sub(r"am/pm", "", cleaned, flags=re.IGNORECASE)
    return any(ch in "dmyhs" for ch in cleaned.lower())


def _style_is_date(style_attr: str | None, wb: _Workbook) -> bool:
    """Date verdict for a cell's style index; unresolved styles are NOT dates (honest unknown)."""
    if style_attr is None:
        return False
    try:
        index = int(style_attr)
    except ValueError:
        return False
    if index < 0 or index >= len(wb.xf_numfmt):
        return False  # style index out of range: unknown -> keep the raw serial
    fmt_id = wb.xf_numfmt[index]
    if fmt_id in _BUILTIN_DATE_FMT_IDS:
        return True
    if fmt_id in wb.fmt_codes:
        return _is_date_format_code(wb.fmt_codes[fmt_id])
    if fmt_id in _BUILTIN_KNOWN_IDS:
        return False  # known builtin, not a date (23-36: locale-dependent, not interpreted)
    return False  # custom id without a resolvable code: unknown -> keep the raw serial


def _format_float(value: float) -> str:
    """Canonical string for a numeric cell (integral doubles lose the '.0')."""
    if value.is_integer():
        return str(int(value))
    return repr(value)


def _format_serial(serial: float, date1904: bool) -> str | None:
    """ISO date/datetime for an Excel serial, or None when the serial has no honest date.

    1900 system (the default): serial 1 = 1900-01-01 .. serial 59 = 1900-02-28;
    serial 60 is Excel's fictitious 1900-02-29 (the 1900 leap-year bug — 1900
    was NOT a leap year) and is refused (None -> raw number, never fabricated);
    serials >= 61 offset from 1899-12-30. Serials < 1 (time-only) have no date
    and stay raw. 1904 system: offset from 1904-01-01, no leap bug, serial 0
    valid. Time-of-day is rounded to milliseconds (Excel's clock resolution).
    """
    try:
        if date1904:
            if serial < 0:
                return None
            base = datetime(1904, 1, 1)
        else:
            if serial < 1:
                return None
            if serial == 60:
                return None
            base = datetime(1899, 12, 31) if serial < 60 else datetime(1899, 12, 30)
        delta = timedelta(seconds=round(serial * 86400, 3))
        moment = base + delta
    except (OverflowError, ValueError):
        return None  # serial outside the representable range: keep the raw number
    if moment.hour == moment.minute == moment.second == moment.microsecond == 0:
        return moment.date().isoformat()
    return moment.isoformat()


# ------------------------------------------------------------------ sheet cell parsing


def _cell_ref(ref: str) -> tuple[int, int]:
    """(row, col) 1-based for a cell reference like 'B12'; corrupt refs refused."""
    match = _CELL_REF_RE.match(ref or "")
    if match is None:
        raise ValueError(f"corrupt cell reference {ref!r} in xlsx")
    letters, digits = match.groups()
    column = 0
    for ch in letters.upper():
        column = column * 26 + (ord(ch) - 64)
    row = int(digits)
    if column > _MAX_COL_INDEX or row > _MAX_ROW_INDEX:
        raise ValueError(
            f"cell reference {ref!r} is beyond Excel's grid limits "
            f"(max column {_MAX_COL_INDEX}, max row {_MAX_ROW_INDEX})"
        )
    return row, column


def _text_of_si(container: ET.Element) -> str:
    return _rich_text(container)


def _cell_value(cell: ET.Element, wb: _Workbook, ref: str) -> str | None:
    """Canonical string value of one <c> element; None for an empty cell."""
    kind = cell.get("t") or "n"
    if kind == "inlineStr":
        is_elem = _find_child(cell, "is")
        return _text_of_si(is_elem) if is_elem is not None else ""
    v_elem = _find_child(cell, "v")
    text = (v_elem.text or "") if v_elem is not None else None
    if kind == "s":
        if text is None:
            return None
        try:
            index = int(text.strip())
        except ValueError:
            raise ValueError(f"corrupt shared-string index {text!r} in cell {ref!r}") from None
        if not 0 <= index < len(wb.shared):
            raise ValueError(
                f"shared string index {index} out of range ({len(wb.shared)} strings) "
                f"in cell {ref!r}: corrupt workbook"
            )
        return wb.shared[index]
    if kind == "str":
        return text if text is not None else ""
    if kind == "b":
        flag = (text or "").strip().lower()
        return "true" if flag in ("1", "true") else "false"
    if kind == "e":
        return text if text is not None else None
    if kind == "d":
        return text  # ISO 8601 date already (rare ECMA extension): keep verbatim
    if kind != "n":
        raise ValueError(f"unsupported cell type t={kind!r} in cell {ref!r}")
    if text is None or text.strip() == "":
        return None  # styled-but-empty cell
    try:
        number = float(text)
    except ValueError:
        raise ValueError(f"corrupt numeric cell value {text!r} in cell {ref!r}") from None
    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"non-finite numeric cell value {text!r} in cell {ref!r}")
    if _style_is_date(cell.get("s"), wb):
        rendered = _format_serial(number, wb.date1904)
        if rendered is not None:
            return rendered
    return _format_float(number)


def _row_values(
    row_elem: ET.Element, row_index: int, covered: frozenset[tuple[int, int]], wb: _Workbook
) -> list[str] | None:
    """Cell strings of one <row> (aligned to column refs), or None when the row is empty."""
    placed: dict[int, str] = {}
    width = 0
    next_col = 1
    for cell in row_elem:
        if _local(cell.tag) != "c":
            continue
        ref = cell.get("r")
        if ref:
            _, column = _cell_ref(ref)
            next_col = column + 1
        else:
            column = next_col
            next_col += 1
        if (row_index, column) in covered:
            continue  # merged-cell policy: covered cells are forced empty
        value = _cell_value(cell, wb, ref or f"implicit({row_index},{column})")
        if value is None or value == "":
            continue  # empty cell (or a cell holding the empty string): nothing to place
        placed[column] = value
        if column > width:
            width = column
    if not placed:
        return None
    return [placed.get(column, "") for column in range(1, width + 1)]


def _collect_merges(zf: zipfile.ZipFile, member: str) -> frozenset[tuple[int, int]]:
    """Covered (row, col) coordinates of every merge range, anchor excluded (one bounded scan).

    Policy (module docstring): the value stays at the anchor; covered cells are
    forced empty. Merge ranges are capped at MAX_MERGE_CELLS per range and per
    sheet so a full-grid merge cannot build a covered-set memory bomb.
    """
    covered: set[tuple[int, int]] = set()
    stream = _GuardedStream(zf.open(member), XLSX_MAX_MEMBER_BYTES, member)
    try:
        parser = ET.iterparse(stream, events=("start", "end"))
        root: ET.Element | None = None
        for event, elem in parser:
            if event == "start":
                if root is None:
                    root = elem
                continue
            name = _local(elem.tag)
            if name == "mergeCell":
                first, second = (elem.get("ref") or ":").split(":", 1) if elem.get("ref") else ("", "")
                row1, col1 = _cell_ref(first)
                row2, col2 = _cell_ref(second or first)
                if row2 < row1 or col2 < col1:
                    raise ValueError(f"corrupt merge range {elem.get('ref')!r} (reversed)")
                area = (row2 - row1 + 1) * (col2 - col1 + 1)
                if area > MAX_MERGE_CELLS or len(covered) + area - 1 > MAX_MERGE_CELLS:
                    raise ValueError(
                        f"refusing merge range {elem.get('ref')!r}: merge coverage exceeds "
                        f"the {MAX_MERGE_CELLS}-cell sanity cap"
                    )
                for row in range(row1, row2 + 1):
                    for column in range(col1, col2 + 1):
                        if (row, column) != (row1, col1):
                            covered.add((row, column))
                if root is not None:
                    root.clear()
            elif name == "mergeCells":
                break  # the single merge block ends the scan
    except ET.ParseError as exc:
        raise ValueError(f"corrupt XML in xlsx member {member!r}: {exc}") from exc
    finally:
        stream.close()
    return frozenset(covered)


def _iter_sheet_rows(wb: _Workbook, scan: _SheetScan, close: bool) -> Iterator[list[str]]:
    """Stream one sheet's non-empty rows (second bounded pass; merge scan is reused)."""
    if scan.ref.member is None:
        raise ValueError(
            f"sheet {scan.ref.name!r} has no resolvable worksheet part in {wb.path!r}"
        )
    stream = _GuardedStream(
        wb.zf.open(scan.ref.member), XLSX_MAX_MEMBER_BYTES, scan.ref.member
    )
    try:
        parser = ET.iterparse(stream, events=("start", "end"))
        root: ET.Element | None = None
        container: ET.Element | None = None
        try:
            for event, elem in parser:
                if event == "start":
                    if root is None:
                        root = elem
                    elif container is None and _local(elem.tag) == "sheetData":
                        container = elem
                    continue
                if _local(elem.tag) != "row":
                    continue
                row_ref = elem.get("r")
                row_index = int(row_ref) if row_ref and row_ref.isdigit() else 0
                values = _row_values(elem, row_index, scan.covered, wb)
                elem.clear()
                if root is not None:
                    root.clear()
                if container is not None:
                    container.clear()
                if values is not None:
                    yield values
        except ET.ParseError as exc:
            raise ValueError(f"corrupt XML in xlsx member {scan.ref.member!r}: {exc}") from exc
    finally:
        stream.close()
        if close:
            wb.zf.close()


def _sheet_has_data(wb: _Workbook, scan: _SheetScan) -> bool:
    """True when the sheet has at least one non-empty row (rows until the first, then stop)."""
    if scan.ref.member is None:
        raise ValueError(
            f"sheet {scan.ref.name!r} has no resolvable worksheet part in {wb.path!r}"
        )
    stream = _GuardedStream(wb.zf.open(scan.ref.member), XLSX_MAX_MEMBER_BYTES, scan.ref.member)
    try:
        parser = ET.iterparse(stream, events=("start", "end"))
        root: ET.Element | None = None
        try:
            for event, elem in parser:
                if event == "start":
                    if root is None:
                        root = elem
                    continue
                if _local(elem.tag) != "row":
                    continue
                row_ref = elem.get("r")
                row_index = int(row_ref) if row_ref and row_ref.isdigit() else 0
                values = _row_values(elem, row_index, scan.covered, wb)
                elem.clear()
                if root is not None:
                    root.clear()
                if values is not None:
                    return True
        except ET.ParseError as exc:
            raise ValueError(f"corrupt XML in xlsx member {scan.ref.member!r}: {exc}") from exc
        return False
    finally:
        stream.close()


def _scan_sheet(wb: _Workbook, ref: _SheetRef) -> _SheetScan:
    """Merge coverage + data presence for one sheet (two bounded partial passes)."""
    if ref.member is None:
        return _SheetScan(ref, frozenset(), False)
    covered = _collect_merges(wb.zf, ref.member)
    partial = _SheetScan(ref, covered, False)
    return _SheetScan(ref, covered, _sheet_has_data(wb, partial))


def _scan_all(wb: _Workbook) -> list[_SheetScan]:
    return [_scan_sheet(wb, ref) for ref in wb.sheets]


# ------------------------------------------------------------------ public API


def list_sheets(path: str) -> list[str]:
    """Sheet display names in workbook order (all sheets, empty ones included)."""
    wb = _open_workbook(path)
    try:
        return [ref.name for ref in wb.sheets]
    finally:
        wb.zf.close()


def _skip_note(empty_names: list[str]) -> str:
    if not empty_names:
        return ""
    shown = ", ".join(empty_names[:3])
    extra = len(empty_names) - 3
    listing = shown + (f", +{extra} more" if extra > 0 else "")
    plural = "s" if len(empty_names) > 1 else ""
    return f" ({len(empty_names)} empty sheet{plural} skipped: {listing})"


def _select_sheet(wb: _Workbook, sheet: str | int) -> _SheetScan:
    """Explicit selection by sheet name (exact, then unique case-insensitive) or 1-based index."""
    if not wb.sheets:
        raise ValueError(f"workbook {wb.path!r} has no sheets")
    if isinstance(sheet, bool):
        raise ValueError("sheet selector must be a name or a 1-based index, not a bool")
    if isinstance(sheet, int):
        if not 1 <= sheet <= len(wb.sheets):
            raise ValueError(
                f"sheet index {sheet} is out of range (workbook has {len(wb.sheets)} sheets)"
            )
        return _scan_sheet(wb, wb.sheets[sheet - 1])
    matches = [ref for ref in wb.sheets if ref.name == sheet]
    if not matches:
        folded = [ref for ref in wb.sheets if ref.name.lower() == sheet.lower()]
        if len(folded) == 1:
            matches = folded
        elif len(folded) > 1:
            raise ValueError(
                f"sheet name {sheet!r} matches multiple sheets case-insensitively: "
                f"{[ref.name for ref in folded]}"
            )
    if len(matches) != 1:
        raise ValueError(
            f"no sheet named {sheet!r} in workbook {wb.path!r} "
            f"(sheets: {[ref.name for ref in wb.sheets]})"
        )
    return _scan_sheet(wb, matches[0])


def iter_sheet_rows(
    path: str, sheet: str | int | None = None
) -> tuple[str, Iterator[list[str]], str]:
    """Stream one worksheet as ``(sheet_name, row_iterator, member)``.

    ``sheet`` selects by display name (exact, then unique case-insensitive) or
    by 1-based workbook order; the default (None) picks the FIRST sheet with
    data — empty sheets are skipped with an honest note in ``member`` (e.g.
    ``"book.xlsx!Ledger (1 empty sheet skipped: Cover)"``). Rows are lists of
    canonical cell strings (see the module docstring's value policy), the
    first row INCLUDED; fully-empty rows are skipped. An explicitly selected
    empty sheet yields no rows and says so in ``member``. A workbook with no
    data in any sheet is refused.
    """
    wb = _open_workbook(path)
    ok = False
    try:
        if not wb.sheets:
            raise ValueError(f"workbook {wb.path!r} has no sheets")
        if sheet is None:
            scans = _scan_all(wb)
            data_scans = [scan for scan in scans if scan.has_data]
            if not data_scans:
                raise ValueError(
                    f"workbook {wb.member_base()!r} has no data rows in any sheet "
                    f"(sheets: {[ref.name for ref in wb.sheets]})"
                )
            chosen = data_scans[0]
            note = _skip_note([scan.ref.name for scan in scans if not scan.has_data])
        else:
            chosen = _select_sheet(wb, sheet)
            note = "" if chosen.has_data else " (empty sheet, no data rows)"
        member = f"{wb.member_base()}!{chosen.ref.name}{note}"
        ok = True
        return chosen.ref.name, _iter_sheet_rows(wb, chosen, close=True), member
    finally:
        if not ok:
            wb.zf.close()


def iter_workbook(
    path: str,
) -> Iterator[tuple[str, Iterator[list[str]], str]]:
    """Stream EVERY sheet with data as ``(sheet_name, row_iterator, member)``, workbook order.

    Multi-sheet ingest primitive: one dataset per sheet is the caller's loop
    (see :func:`sheet_dataset_names` for the safe deterministic dataset names
    that mirror the lake's ``_validate_name`` rules). Empty sheets are skipped
    and honestly reported in every yielded ``member`` string. Consume each
    sheet's rows before advancing to the next sheet.
    """
    wb = _open_workbook(path)
    try:
        if not wb.sheets:
            raise ValueError(f"workbook {wb.path!r} has no sheets")
        scans = _scan_all(wb)
        if not any(scan.has_data for scan in scans):
            raise ValueError(
                f"workbook {wb.member_base()!r} has no data rows in any sheet "
                f"(sheets: {[ref.name for ref in wb.sheets]})"
            )
        note = _skip_note([scan.ref.name for scan in scans if not scan.has_data])
        for scan in scans:
            if not scan.has_data:
                continue  # empty sheet: skipped with the honest note in `member`
            member = f"{wb.member_base()}!{scan.ref.name}{note}"
            yield scan.ref.name, _iter_sheet_rows(wb, scan, close=False), member
    finally:
        wb.zf.close()


# ------------------------------------------------------------------ dataset naming


def sheet_dataset_name(base: str, sheet_name: str, taken: set[str] | None = None) -> str:
    """Safe, deterministic dataset name for one sheet: ``{base}_{sanitized}``.

    Mirrors the lake's ``_validate_name`` rules (studio/datalake.py): only
    ``[A-Za-z0-9_-.]``, at most 64 chars, never all-dots, never ending in a
    dot. The sheet name is sanitized (illegal runs become ``_``), truncated to
    fit, and de-duplicated case-INSENSITIVELY (the lake's registry is
    case-insensitive) with ``_2``, ``_3`` ... suffixes in first-seen order.
    ``base`` is assumed to already be a valid dataset name (the lake validates
    it on registration).
    """
    if taken is None:
        taken = set()
    sanitized = re.sub(r"[^0-9A-Za-z_\-.]+", "_", str(sheet_name)).strip(".") or "sheet"
    stem = f"{base}_{sanitized}"[:64].strip(".") or "sheet"
    if stem.lower() not in taken:
        taken.add(stem.lower())
        return stem
    counter = 2
    while True:
        suffix = f"_{counter}"
        candidate = (stem[: 64 - len(suffix)].rstrip(".") + suffix).strip(".")
        if candidate.lower() not in taken:
            taken.add(candidate.lower())
            return candidate
        counter += 1


def sheet_dataset_names(sheet_names: list[str] | tuple[str, ...], base: str) -> list[str]:
    """Dataset names for a list of sheet names (deterministic order, deduped)."""
    taken: set[str] = set()
    return [sheet_dataset_name(base, sheet_name, taken) for sheet_name in sheet_names]
