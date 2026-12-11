"""Wave 1 xlsx ingest + zip-security tests (agent: w1-xlsx) — Item 2.

End-to-end: an .xlsx flows through the SAME tabular_io path as csv, so
``DataLake.register_file`` (and the CLI's ``ingest --file``) ingest sheets
with ZERO datalake changes; the ``sheet=`` loader option selects a worksheet
programmatically, and the multi-sheet fan-out is the caller's loop over
``iter_workbook`` + ``sheet_dataset_names`` (the INTEGRATION TODO for the
lake agent). The R5 acceptance is pinned too: a currency-formatted TEXT
column ("$1,200" / "(500)" / "50%" — the exact examples R5 cites for
``parse_dirty_numeric``) reaches the numeric domain and fires the
parse_dirty_numeric suggestion.

Security mirrors tests/test_studio_security.py's attack-class style: an .xlsx
IS a zip of untrusted XML, so member-name traversal, duplicate members, size
caps (declared AND actual-read), DTD/ENTITY refusal (billion laughs —
ElementTree expands internal entities), and no-extraction-to-disk are each
pinned with a hostile fixture.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from libs.harness_core import tabular_io, xlsx_reader
from studio import cli
from studio.datalake import DataLake
from studio.prep_session import PrepSession
from tests._xlsx_fixtures import (
    STYLE_BUILTIN_DATE,
    cell,
    istr,
    plain_si,
    row,
    sheet_xml,
    sstr,
    styles_with_date,
    build_xlsx,
)


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


def _ledger_book(path: Path) -> Path:
    """A two-sheet workbook: an empty Cover sheet + a typed Ledger sheet."""
    return build_xlsx(
        path,
        sheets=[
            {"name": "Cover", "xml": sheet_xml(rows=[])},
            {
                "name": "Ledger",
                "xml": sheet_xml(
                    rows=[
                        row(1, [sstr("A1", 0), sstr("B1", 1), sstr("C1", 2), sstr("D1", 3), istr("E1", "note")]),
                        row(2, [sstr("A2", 4), cell("B2", v="1200"), cell("C2", v="45292", s=STYLE_BUILTIN_DATE),
                                cell("D2", v="1", t="b"), istr("E2", "first row")]),
                        row(3, [sstr("A3", 5), cell("B3", v="-42.5"), cell("C3", v="45292.5", s=STYLE_BUILTIN_DATE),
                                cell("D3", v="0", t="b"), istr("E3", "second row")]),
                    ]
                ),
            },
        ],
        shared_strings=[
            plain_si("id"), plain_si("amount"), plain_si("as_of"), plain_si("active"),
            plain_si("C-001"), plain_si("C-002"),
        ],
        styles_xml=styles_with_date(),
    )


# ---------------------------------------------------------------------------
# 1 — end-to-end ingest through the unchanged datalake
# ---------------------------------------------------------------------------


def test_register_file_xlsx_end_to_end(lake: DataLake, tmp_path: Path) -> None:
    """"studio ingest --file ledger.xlsx" at the lake level: rows in, harness
    runs, sidecars written — zero datalake changes (register_file -> iter_rows)."""
    book = _ledger_book(tmp_path / "ledger.xlsx")
    handle = lake.register_file("ledger", str(book))

    assert handle.row_count == 2
    assert handle.column_count == 5
    assert handle.latest_version == 1
    assert handle.industry  # the FULL harness already ran (_store_version behavior)

    # stored CSV: canonical strings, exactly what the csv path would store
    stored = (lake.datasets_dir / "ledger" / "data_v1.csv").read_text(encoding="utf-8")
    assert stored.splitlines() == [
        "id,amount,as_of,active,note",
        "C-001,1200,2024-01-01,true,first row",
        "C-002,-42.5,2024-01-01T12:00:00,false,second row",
    ]

    # best-effort typed read-back (the honest-CSV contract)
    back = lake.get_rows("ledger")
    assert back[0]["amount"] == 1200 and isinstance(back[0]["amount"], int)
    assert back[1]["amount"] == -42.5
    assert back[0]["active"] is True and back[1]["active"] is False
    assert back[0]["as_of"] == "2024-01-01"  # datetime dtype reads back as strings

    dtypes = {column.name: column.dtype for column in lake.get_profile("ledger").columns}
    assert dtypes["amount"] == "numeric"
    assert dtypes["active"] == "boolean"
    assert dtypes["as_of"] == "datetime"

    # honest empty-sheet note rides the member string into the profile metadata
    meta = lake.get_profile("ledger").metadata or {}
    assert meta.get("lake_source_member") == "ledger.xlsx!Ledger (1 empty sheet skipped: Cover)"

    # the ingest scan covers xlsx-sourced rows like any other ingest
    scan = lake.ingest_scan("ledger")
    assert scan is not None and scan["suspicious_cells"] == 0
    assert scan["row_count"] == 2


def test_cli_ingest_xlsx(lake: DataLake, tmp_path: Path, capsys) -> None:
    """The `python -m studio.cli ingest --name N --file book.xlsx` equivalent, in-process."""
    book = _ledger_book(tmp_path / "ledger.xlsx")
    rc = cli.main(
        ["ingest", "--name", "ledger", "--file", str(book), "--root", str(lake.root)]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "ledger" in out and "2" in out
    assert lake.latest_version("ledger") == 1
    assert [row["amount"] for row in lake.get_rows("ledger")] == [1200, -42.5]


def test_register_url_xlsx_flows_through_the_same_loader(
    lake: DataLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The single outbound channel lands .xlsx files in the same iter_rows path
    (download monkeypatched — the byte-pinned register_url call shape is untouched)."""
    payload = _ledger_book(tmp_path / "seed.xlsx").read_bytes()

    def fake_download(url: str, local_path: str, timeout: int = 300, **guards: object) -> str:
        Path(local_path).write_bytes(payload)
        return local_path

    monkeypatch.setattr(tabular_io, "download", fake_download)
    handle = lake.register_url("ledger", "https://example.test/ledger.xlsx")
    assert handle.row_count == 2
    assert [row["amount"] for row in lake.get_rows("ledger")] == [1200, -42.5]


def test_register_file_selects_a_sheet_by_loader_option(lake: DataLake, tmp_path: Path) -> None:
    """sheet= flows through load_kwargs into iter_rows: Q2 ingests, default skips it."""
    book = tmp_path / "book.xlsx"
    build_xlsx(
        book,
        sheets=[
            {"name": "Q1", "xml": sheet_xml(rows=[
                row(1, [istr("A1", "period"), istr("B1", "value")]),
                row(2, [istr("A2", "Q1"), cell("B2", v="1")]),
            ])},
            {"name": "Q2", "xml": sheet_xml(rows=[
                row(1, [istr("A1", "period"), istr("B1", "value")]),
                row(2, [istr("A2", "Q2"), cell("B2", v="2")]),
            ])},
        ],
    )
    lake.register_file("default_pick", str(book))  # default = first sheet with data
    lake.register_file("q2", str(book), sheet="Q2")

    assert lake.get_rows("default_pick")[0]["period"] == "Q1"
    assert lake.get_rows("q2")[0]["period"] == "Q2"
    meta = lake.get_profile("q2").metadata or {}
    assert meta.get("lake_source_member") == "book.xlsx!Q2"


def test_forty_sheet_sprawl_registers_forty_named_datasets(lake: DataLake, tmp_path: Path) -> None:
    """R5 F18's 40-sheet workbook: the public-API loop lands 40 datasets, deduped,
    each with the auto-harness snapshot — the fan-out `studio ingest --file`
    needs one _register_stream hook (see the report's INTEGRATION TODO)."""
    book = tmp_path / "workbook.xlsx"
    sheets = [
        {"name": f"Region {n} Sales", "xml": sheet_xml(rows=[
            row(1, [sstr("A1", 0), sstr("B1", 1)]),
            row(2, [cell(f"A{n}", v=str(n)), cell(f"B{n}", v=f"{n}.5")]),
        ])}
        for n in range(1, 41)
    ]
    build_xlsx(book, sheets=sheets, shared_strings=[plain_si("region"), plain_si("amount")])

    data_sheets = [name for name, _, _ in xlsx_reader.iter_workbook(str(book))]
    assert len(data_sheets) == 40
    for dataset, sheet in zip(xlsx_reader.sheet_dataset_names(data_sheets, "sprawl"), data_sheets):
        lake.register_file(dataset, str(book), sheet=sheet)

    registered = {handle.name: handle for handle in lake.list_datasets()}
    assert len(registered) == 40
    assert "sprawl_Region_1_Sales" in registered and "sprawl_Region_40_Sales" in registered
    for name, handle in registered.items():
        assert handle.row_count == 1 and handle.industry  # harness ran per sheet
    assert lake.get_rows("sprawl_Region_7_Sales")[0]["amount"] == 7.5


def test_same_xlsx_byte_identical_lake_csv(tmp_path: Path) -> None:
    """Item 3 determinism at the lake level: same workbook -> byte-identical stored CSV."""
    book = _ledger_book(tmp_path / "ledger.xlsx")
    csvs = []
    for i in range(2):
        lake = DataLake(root=tmp_path / f"lake{i}")
        lake.register_file("ledger", str(book))
        csvs.append((lake.datasets_dir / "ledger" / "data_v1.csv").read_bytes())
    assert csvs[0] == csvs[1]


def test_csv_file_and_csv_zip_paths_are_unchanged(lake: DataLake, tmp_path: Path) -> None:
    """Regression guard: the csv dispatch (plain + zip + traversal-name zip) is intact."""
    plain = tmp_path / "plain.csv"
    plain.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    handle = lake.register_file("plain", str(plain), has_header=True)
    assert handle.row_count == 2

    archive = tmp_path / "arch.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../evil.csv", "a,b\n1,2\n")  # stays an archive key (existing behavior)
    handle = lake.register_file("arch", str(archive), has_header=True)
    assert handle.row_count == 1
    meta = lake.get_profile("arch").metadata or {}
    assert meta.get("lake_source_member") == "../evil.csv"


# ---------------------------------------------------------------------------
# 2 — the R5 acceptance: currency text reaches parse_dirty_numeric's domain
# ---------------------------------------------------------------------------


def test_currency_column_fires_the_parse_dirty_numeric_suggestion(lake: DataLake, tmp_path: Path) -> None:
    """R5 Item 6 acceptance: "$1,200" / "(500)" / "50%" text cells (the exact
    examples R5 cites) profile as numeric and the prep suggestion fires —
    end-to-end with no CSV conversion step."""
    book = tmp_path / "ledger.xlsx"
    build_xlsx(
        book,
        sheets=[
            {
                "name": "Ledger",
                "xml": sheet_xml(
                    rows=[
                        row(1, [sstr("A1", 0), sstr("B1", 1), sstr("C1", 2)]),
                        row(2, [sstr("A2", 3), istr("B2", "$1,200"), cell("C2", v="10")]),
                        row(3, [sstr("A3", 4), istr("B3", "(500)"), cell("C3", v="20")]),
                        row(4, [sstr("A4", 5), istr("B4", "50%"), cell("C4", v="30")]),
                    ]
                ),
            }
        ],
        shared_strings=[plain_si("id"), plain_si("price"), plain_si("qty"),
                        plain_si("R-1"), plain_si("R-2"), plain_si("R-3")],
    )
    lake.register_file("ledger", str(book))

    dtypes = {column.name: column.dtype for column in lake.get_profile("ledger").columns}
    assert dtypes["price"] == "numeric"  # parse_dirty_numeric's domain, via the profiler
    assert [row["price"] for row in lake.get_rows("ledger")] == [1200.0, -500.0, 50.0]

    suggestions = PrepSession(lake).suggest("ledger")
    dirty = [s for s in suggestions if s["action_id"] == "parse_dirty_numeric"]
    assert dirty, suggestions
    assert dirty[0]["params"] == {"columns": ["price"]}
    assert "$1,200" in dirty[0]["reason"]


# ---------------------------------------------------------------------------
# 3 — zip-security attack classes (xlsx IS a zip; mirror test_studio_security.py)
# ---------------------------------------------------------------------------


def test_member_traversal_names_refused(lake: DataLake, tmp_path: Path) -> None:
    """"../evil.xml" members never even open: OOXML members must be clean relative paths."""
    for evil in ("../evil.xml", "..\\evil.xml", "/absolute/x.xml", "C:/evil.xml"):
        book = tmp_path / "evil.xlsx"
        build_xlsx(
            book,
            sheets=[{"name": "S", "xml": sheet_xml(rows=[row(1, [cell("A1", v="1")])])}],
            extra_members=[(evil, b"<evil/>")],
        )
        with pytest.raises(ValueError, match="unsafe member name"):
            lake.register_file("evil", str(book))


def test_duplicate_member_names_refused(lake: DataLake, tmp_path: Path) -> None:
    """Two members with one name = a smuggling slot: the whole package is refused."""
    book = tmp_path / "dup.xlsx"
    with pytest.warns(UserWarning, match="Duplicate name"):  # zipfile warns while WRITING it
        build_xlsx(
            book,
            sheets=[{"name": "S", "xml": sheet_xml(rows=[row(1, [cell("A1", v="1")])])}],
            extra_members=[("xl/worksheets/sheet1.xml", b"<worksheet/>")],
        )
    with pytest.raises(ValueError, match="duplicate member name"):
        lake.register_file("dup", str(book))


def test_member_size_cap_refused(lake: DataLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A member declaring more than the cap is refused before a single byte is parsed."""
    book = tmp_path / "fat.xlsx"
    build_xlsx(
        book,
        sheets=[{"name": "S", "xml": sheet_xml(rows=[row(1, [cell("A1", v="1")])])}],
        extra_members=[("xl/padding.bin", b"\0" * 50_000)],
    )
    monkeypatch.setattr(xlsx_reader, "XLSX_MAX_MEMBER_BYTES", 10_000)
    with pytest.raises(ValueError, match="member cap"):
        lake.register_file("fat", str(book))


def test_total_size_cap_refused(lake: DataLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Many honest members summing over the total cap: refused (zip-of-bombs bound)."""
    book = tmp_path / "many.xlsx"
    build_xlsx(
        book,
        sheets=[{"name": "S", "xml": sheet_xml(rows=[row(1, [cell("A1", v="1")])])}],
        extra_members=[("xl/pad1.bin", b"\0" * 15_000), ("xl/pad2.bin", b"\0" * 15_000)],
    )
    monkeypatch.setattr(xlsx_reader, "XLSX_MAX_TOTAL_BYTES", 20_000)
    with pytest.raises(ValueError, match="total.*cap|cap"):
        lake.register_file("many", str(book))


def test_read_cap_catches_zip_headers_that_lie() -> None:
    """Defence in depth: the ACTUAL decompressed byte count is enforced while
    reading, so lying file_size headers cannot smuggle a stream bomb through."""
    stream = xlsx_reader._GuardedStream(io.BytesIO(b"x" * 100), cap=10, member="m")
    with pytest.raises(ValueError, match="member cap"):
        while stream.read(3):
            pass


def test_stream_dtd_scanner_catches_markers_split_across_reads() -> None:
    """The streaming scanner carries a tail window so a marker split across
    two read() boundaries is still refused before ElementTree expands it."""
    payload = b"aaaa<!DOCT" + b"YPE lolz [...]><x/>"
    stream = xlsx_reader._GuardedStream(io.BytesIO(payload), cap=1000, member="m")
    with pytest.raises(ValueError, match="DTD"):
        while stream.read(4):
            pass


def test_billion_laughs_sheet_member_refused(lake: DataLake, tmp_path: Path) -> None:
    """A DTD entity bomb inside a worksheet part: refused BEFORE expansion —
    ElementTree expands internal entities, so DTDs are refused outright
    (ECMA-376 forbids them in parts)."""
    laugh = (
        b'<?xml version="1.0"?>'
        b"<!DOCTYPE lolz ["
        b'<!ENTITY lol "lol">'
        b'<!ENTITY lol1 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">'
        b'<!ENTITY lol2 "&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;">'
        b'<!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">'
        b"]>"
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b"<sheetData><row r=\"1\"><c r=\"A1\" t=\"n\"><v>&lol3;</v></c></row></sheetData></worksheet>"
    )
    book = tmp_path / "laugh.xlsx"
    build_xlsx(book, sheets=[{"name": "S", "raw": laugh}])
    with pytest.raises(ValueError, match="DTD"):
        lake.register_file("laugh", str(book))


def test_billion_laughs_in_shared_strings_refused(lake: DataLake, tmp_path: Path) -> None:
    """Same attack through a whole-member part (shared strings): the capped
    read path refuses the DTD before parsing."""
    book = tmp_path / "laugh.xlsx"
    styles_with_dtd = (
        '<?xml version="1.0"?><!DOCTYPE styleSheet [<!ENTITY xxe "lol">]>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"/>'
    )
    build_xlsx(
        book,
        sheets=[{"name": "S", "xml": sheet_xml(rows=[row(1, [cell("A1", v="1", s=1)])])}],
        styles_xml=styles_with_dtd,
    )
    with pytest.raises(ValueError, match="DTD"):
        lake.register_file("laugh", str(book))


def test_ingest_never_extracts_to_disk(lake: DataLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Parse-from-streams proof: with extract/extractall booby-trapped, a full
    ingest still succeeds and nothing appears outside the lake root."""
    def _booby(*args: object, **kwargs: object) -> None:
        raise AssertionError("xlsx ingest must never call ZipFile.extract*")

    monkeypatch.setattr(zipfile.ZipFile, "extract", _booby)
    monkeypatch.setattr(zipfile.ZipFile, "extractall", _booby)

    book = _ledger_book(tmp_path / "ledger.xlsx")
    handle = lake.register_file("ledger", str(book))
    assert handle.row_count == 2
    assert not (tmp_path / "xl").exists()
    assert not (tmp_path / "[Content_Types].xml").exists()
    assert list(tmp_path.rglob("*.xml")) == []  # the lake's own sidecars are .json/.csv


# ---------------------------------------------------------------------------
# 4 — cross-validation against a real producer (openpyxl only here, never in product)
# ---------------------------------------------------------------------------


def test_openpyxl_written_workbook_parses_identically(lake: DataLake, tmp_path: Path) -> None:
    """A workbook from the most common Python producer must round-trip through
    the stdlib reader: numbers, dates, booleans, shared strings."""
    openpyxl = pytest.importorskip("openpyxl")
    from datetime import datetime as dt

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"
    ws.append(["id", "amount", "as_of", "active", "note"])
    ws.append(["A-1", 1200, dt(2024, 1, 1), True, "hello"])
    ws.append(["A-2", -42.5, dt(2023, 3, 15, 12, 30), False, "world"])
    book = tmp_path / "real.xlsx"
    wb.save(str(book))

    name, rows, member = xlsx_reader.iter_sheet_rows(str(book))
    assert name == "Data" and member == "real.xlsx!Data"
    assert list(rows) == [
        ["id", "amount", "as_of", "active", "note"],
        ["A-1", "1200", "2024-01-01", "true", "hello"],
        ["A-2", "-42.5", "2023-03-15T12:30:00", "false", "world"],
    ]

    lake.register_file("real", str(book))
    back = lake.get_rows("real")
    assert [row["amount"] for row in back] == [1200, -42.5]
    assert [row["active"] for row in back] is not None
    assert back[0]["as_of"] == "2024-01-01"
