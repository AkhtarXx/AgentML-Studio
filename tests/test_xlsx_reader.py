"""Wave 1 xlsx reader tests (agent: w1-xlsx) — Item 1: the pure-stdlib OOXML reader.

Evidence (R5 — Data Engineering Senior, Item 6,
docs/research/2026-practitioner-research/expert-reviews/R5_data_engineering_senior.md):
"someone manually exports from SAP, pastes it into Excel… That is the entire
stack", 60–100 manual hours/month, 40-sheet workbooks (F18) — the reader must
handle sheet sprawl, date serials (including Excel's 1900-leap-year bug),
merged cells with a never-fabricate policy, and empty sheets honestly, all
deterministically, with no openpyxl anywhere (the stdlib-first ethos of
exporters.py's "no pyyaml" stance).

Every fixture is built programmatically with zipfile (tests/_xlsx_fixtures.py):
minimal-but-valid OOXML packages, adversarial members included.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from libs.harness_core import tabular_io, xlsx_reader
from tests._xlsx_fixtures import (
    STYLE_BUILTIN_DATE,
    STYLE_CUSTOM_DATE,
    cell,
    istr,
    plain_si,
    rich_si,
    row,
    sheet_xml,
    sstr,
    styles_with_date,
    build_xlsx,
)


def _rows_of(path: str | Path, sheet: str | int | None = None) -> tuple[str, list[list[str]], str]:
    name, rows, member = xlsx_reader.iter_sheet_rows(str(path), sheet=sheet)
    return name, list(rows), member


# --------------------------------------------------------------------- round-trip


def test_shared_inline_numbers_booleans_and_dates_roundtrip(tmp_path: Path) -> None:
    """Every required cell kind parses through the canonical string contract."""
    book = tmp_path / "mixed.xlsx"
    build_xlsx(
        book,
        sheets=[
            {
                "name": "Ledger",
                "xml": sheet_xml(
                    rows=[
                        row(1, [sstr("A1", 0), sstr("B1", 1), sstr("C1", 2), sstr("D1", 3), sstr("E1", 4)]),
                        # shared strings, integral + fractional numbers, dates via
                        # custom fmt (s=1) and builtin fmt 14 (s=2), boolean, inline
                        row(2, [cell("A2", v="1200"), cell("B2", v="45292", s=STYLE_CUSTOM_DATE),
                                cell("C2", v="1", t="b"), istr("D2", "$1,200"),
                                cell("E2", v="45292.5", s=STYLE_BUILTIN_DATE)]),
                        row(3, [cell("A3", v="-42.5"), cell("B3", v="0.5"),
                                cell("C3", v="0", t="b"), istr("D3", "(500)"),
                                cell("E3", v="25569", s=STYLE_BUILTIN_DATE)]),
                    ]
                ),
            }
        ],
        shared_strings=[
            plain_si("amount"), plain_si("as_of"), plain_si("active"), plain_si("debit"),
            plain_si("stamp"),
        ],
        styles_xml=styles_with_date(),
    )
    name, rows, member = _rows_of(book)
    assert name == "Ledger" and member == "mixed.xlsx!Ledger"
    assert rows == [
        ["amount", "as_of", "active", "debit", "stamp"],
        ["1200", "2024-01-01", "true", "$1,200", "2024-01-01T12:00:00"],
        ["-42.5", "0.5", "false", "(500)", "1970-01-01"],
    ]


def test_formula_string_error_and_iso_date_cells(tmp_path: Path) -> None:
    """t="str" formula results, t="e" error literals and t="d" ISO cells are kept verbatim."""
    book = tmp_path / "edge.xlsx"
    build_xlsx(
        book,
        sheets=[
            {
                "name": "S",
                "xml": sheet_xml(
                    rows=[
                        row(1, [cell("A1", v="CONCAT", t="str"), cell("B1", v="#DIV/0!", t="e"),
                                cell("C1", v="2020-01-02T03:04:05", t="d")]),
                    ]
                ),
            }
        ],
    )
    _, rows, _ = _rows_of(book)
    assert rows == [["CONCAT", "#DIV/0!", "2020-01-02T03:04:05"]]


def test_rich_text_runs_concatenate_and_phonetic_hints_excluded(tmp_path: Path) -> None:
    book = tmp_path / "rich.xlsx"
    build_xlsx(
        book,
        sheets=[
            {
                "name": "S",
                "xml": sheet_xml(rows=[row(1, [sstr("A1", 0), sstr("B1", 1)])]),
            }
        ],
        shared_strings=[
            rich_si("Hello, ", "world"),  # runs concatenate in order
            "<si><t>kanji</t><rPh><t>phonetic</t></rPh></si>",  # rPh is metadata, not data
        ],
    )
    _, rows, _ = _rows_of(book)
    assert rows[0] == ["Hello, world", "kanji"]


def test_sparse_cells_gap_rows_and_implicit_references(tmp_path: Path) -> None:
    """Cells align by reference; gap rows vanish; missing r= falls back to sequence."""
    book = tmp_path / "sparse.xlsx"
    sheet = sheet_xml(
        rows=[
            row(1, [sstr("A1", 0), sstr("C1", 1)]),  # B1 missing -> "" at index 1
            # row 2 has NO <row> element at all (a gap) -> skipped like a blank csv line
            row(3, [cell("A3", v="7")]),
            # row 4: cells without r= take the next sequential column
            '<row r="4"><c t="s"><v>0</v></c><c><v>9</v></c></row>',
        ]
    )
    build_xlsx(book, sheets=[{"name": "S", "xml": sheet}],
               shared_strings=[plain_si("first"), plain_si("first-col")])
    _, rows, _ = _rows_of(book)
    assert rows == [["first", "", "first-col"], ["7"], ["first", "9"]]


def test_header_sniffing_matches_the_csv_path(tmp_path: Path) -> None:
    """Same sniffing contract as csv: non-numeric first row => header; all-numeric => col_N."""
    headed = tmp_path / "headed.xlsx"
    build_xlsx(headed, sheets=[{"name": "S", "xml": sheet_xml(
        rows=[row(1, [sstr("A1", 0), sstr("B1", 1)]), row(2, [cell("A2", v="1"), cell("B2", v="2")])])}],
        shared_strings=[plain_si("name"), plain_si("qty")])
    header, rows, _ = tabular_io.iter_rows(str(headed))
    assert header == ["name", "qty"]
    assert list(rows) == [{"name": "1", "qty": "2"}]

    headerless = tmp_path / "headerless.xlsx"
    build_xlsx(headerless, sheets=[{"name": "S", "xml": sheet_xml(
        rows=[row(1, [cell("A1", v="1"), cell("B1", v="2")]),
              row(2, [cell("A2", v="3"), istr("B2", "x")])])}])
    header, rows, _ = tabular_io.iter_rows(str(headerless))
    assert header == ["col_1", "col_2"]
    assert list(rows) == [{"col_1": "1", "col_2": "2"}, {"col_1": "3", "col_2": "x"}]


# --------------------------------------------------------------------- dates


def test_1900_epoch_serials_and_the_leap_year_bug(tmp_path: Path) -> None:
    """Serial 60 is Excel's fictitious 1900-02-29 — it has NO honest Gregorian date.

    Documented policy: the raw serial is kept ("60") rather than fabricating a
    date; the neighbours map through the two epoch offsets exactly.
    """
    book = tmp_path / "epoch.xlsx"
    serials = [1, 59, 60, 61, 25569, 45292, 60.5, 59.5, 45000.1]
    build_xlsx(
        book,
        sheets=[{"name": "S", "xml": sheet_xml(
            rows=[row(r + 1, [cell(f"A{r + 1}", v=str(s), s=STYLE_BUILTIN_DATE)])
                  for r, s in enumerate(serials)])}],
        styles_xml=styles_with_date(),
    )
    _, rows, _ = _rows_of(book)
    assert [r[0] for r in rows] == [
        "1900-01-01",
        "1900-02-28",
        "60",  # Excel's phantom Feb 29 1900: refused, never fabricated
        "1900-03-01",
        "1970-01-01",
        "2024-01-01",
        "1900-02-28T12:00:00",  # 60.5 straddles the phantom day: real Feb 28 noon
        "1900-02-28T12:00:00",
        "2023-03-15T02:24:00",  # millisecond rounding kills float noise
    ]


def test_1904_epoch_system(tmp_path: Path) -> None:
    book = tmp_path / "oldmac.xlsx"
    build_xlsx(
        book,
        sheets=[{"name": "S", "xml": sheet_xml(
            rows=[row(1, [cell("A1", v="0", s=STYLE_BUILTIN_DATE), cell("B1", v="1", s=STYLE_BUILTIN_DATE),
                          cell("C1", v="367", s=STYLE_BUILTIN_DATE), cell("D1", v="0.5", s=STYLE_BUILTIN_DATE)])])}],
        styles_xml=styles_with_date(),
        date1904=True,
    )
    _, rows, _ = _rows_of(book)
    assert rows == [["1904-01-01", "1904-01-02", "1905-01-02", "1904-01-01T12:00:00"]]


def test_time_only_and_pre_epoch_serials_stay_raw(tmp_path: Path) -> None:
    """Serials < 1 (time-only cells) and negatives have no date: they stay numbers."""
    book = tmp_path / "timeonly.xlsx"
    build_xlsx(
        book,
        sheets=[{"name": "S", "xml": sheet_xml(
            rows=[row(1, [cell("A1", v="0.5", s=STYLE_BUILTIN_DATE), cell("B1", v="-5", s=STYLE_BUILTIN_DATE)])])}],
        styles_xml=styles_with_date(),
    )
    _, rows, _ = _rows_of(book)
    assert rows == [["0.5", "-5"]]


def test_unknown_or_locale_formats_keep_the_raw_serial(tmp_path: Path) -> None:
    """No styles part, out-of-range style index, or custom numFmtId without a code
    entry is an UNKNOWN format: the serial is honestly kept, never a fabricated date."""
    missing_code_styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="200"/></cellXfs>'
        "</styleSheet>"
    )
    book = tmp_path / "nostyles.xlsx"
    build_xlsx(
        book,
        sheets=[{"name": "S", "xml": sheet_xml(
            rows=[row(1, [cell("A1", v="45292"), cell("B1", v="45292", s=99), cell("C1", v="45292", s=1)])])}],
        styles_xml=missing_code_styles,
    )
    _, rows, _ = _rows_of(book)
    assert rows == [["45292", "45292", "45292"]]

    bare = tmp_path / "bare.xlsx"
    build_xlsx(bare, sheets=[{"name": "S", "xml": sheet_xml(
        rows=[row(1, [cell("A1", v="45292", s=STYLE_BUILTIN_DATE)])])}])
    _, rows, _ = _rows_of(bare)  # no styles.xml at all: unknown -> raw
    assert rows == [["45292"]]


def test_locale_dependent_builtin_formats_are_not_interpreted(tmp_path: Path) -> None:
    """Builtin id 14 is a date; builtin id 2 (0.00) is not — and locale-dependent
    ids 23-36 are deliberately not interpreted (module docstring)."""
    book = tmp_path / "locale.xlsx"
    build_xlsx(
        book,
        sheets=[{"name": "S", "xml": sheet_xml(
            rows=[row(1, [cell("A1", v="45292", s=2), cell("B1", v="45292", s=3)])])}],
        styles_xml=styles_with_date(),
    )
    _, rows, _ = _rows_of(book)
    assert rows == [["2024-01-01", "45292"]]


def test_number_canonicalization(tmp_path: Path) -> None:
    """Integral doubles lose the '.0' (csv parity); non-integral keep repr form."""
    book = tmp_path / "nums.xlsx"
    build_xlsx(
        book,
        sheets=[{"name": "S", "xml": sheet_xml(
            rows=[row(1, [cell("A1", v="1200.0"), cell("B1", v="1200.5"), cell("C1", v="1e3"),
                          cell("D1", v="0.1"), cell("E1", v="1e21"), cell("F1", v="-0.25")])])}],
    )
    _, rows, _ = _rows_of(book)
    assert rows == [["1200", "1200.5", "1000", "0.1", "1000000000000000000000", "-0.25"]]


# --------------------------------------------------------------------- merged cells


def test_merged_cells_value_at_anchor_empty_elsewhere(tmp_path: Path) -> None:
    """Documented policy: anchor keeps the value; covered cells are FORCED empty —
    even when the XML smuggles stray values into them. Spread is never fabricated."""
    book = tmp_path / "merged.xlsx"
    build_xlsx(
        book,
        sheets=[
            {
                "name": "M",
                "xml": sheet_xml(
                    rows=[
                        row(1, [sstr("A1", 0), sstr("B1", 1), sstr("C1", 2)]),
                        # merge B2:C3; B2 anchor holds the value; C2/B3/C3 carry
                        # stray values in the XML that MUST be blanked
                        row(2, [cell("A2", v="10"), cell("B2", v="42"), cell("C2", v="999")]),
                        row(3, [cell("A3", v="20"), cell("B3", v="777"), cell("C3", v="888")]),
                        # merge A4:C5 with an empty anchor: row 4's only content (C4)
                        # is covered -> the whole row becomes empty -> skipped
                        row(4, [cell("C4", v="555")]),
                    ],
                    merges=["B2:C3", "A4:C5"],
                ),
            }
        ],
        shared_strings=[plain_si("id"), plain_si("group"), plain_si("note")],
    )
    header, rows, _ = tabular_io.iter_rows(str(book))
    assert header == ["id", "group", "note"]
    assert list(rows) == [
        {"id": "10", "group": "42"},  # anchor kept, covered C2 blanked
        {"id": "20"},                  # B3/C3 covered -> empty
    ]  # rows 4/5 (empty-anchored merge) yield nothing


def test_merge_range_bomb_refused(tmp_path: Path) -> None:
    """A full-grid merge would build a billion-entry covered set: refused."""
    book = tmp_path / "bomb.xlsx"
    build_xlsx(
        book,
        sheets=[{"name": "S", "xml": sheet_xml(
            rows=[row(1, [cell("A1", v="1")])], merges=["A1:XFD1048576"])}],
    )
    with pytest.raises(ValueError, match="merge"):
        _rows_of(book)


# --------------------------------------------------------------------- sheets and naming


def test_empty_sheets_skipped_with_honest_note(tmp_path: Path) -> None:
    """Default selection = first sheet WITH data; empty sheets are skipped and named."""
    book = tmp_path / "book.xlsx"
    build_xlsx(
        book,
        sheets=[
            {"name": "Cover", "xml": sheet_xml(rows=[])},
            {"name": "Ledger", "xml": sheet_xml(rows=[row(1, [cell("A1", v="1")])])},
            # a shared-string cell pointing at an EMPTY string is an empty row
            {"name": "Notes", "xml": sheet_xml(rows=[row(1, [sstr("A1", 0)])])},
            {"name": "Trailing", "xml": sheet_xml(rows=[])},
        ],
        shared_strings=[plain_si("")],
    )
    name, rows, member = _rows_of(book)
    assert name == "Ledger"
    assert member == "book.xlsx!Ledger (3 empty sheets skipped: Cover, Notes, Trailing)"
    assert rows == [["1"]]

    assert xlsx_reader.list_sheets(str(book)) == ["Cover", "Ledger", "Notes", "Trailing"]
    yielded = [(sheet, list(r), m) for sheet, r, m in xlsx_reader.iter_workbook(str(book))]
    assert [entry[0] for entry in yielded] == ["Ledger"]
    assert all(entry[2].endswith("(3 empty sheets skipped: Cover, Notes, Trailing)") for entry in yielded)


def test_all_empty_workbook_is_refused(tmp_path: Path) -> None:
    book = tmp_path / "empty.xlsx"
    build_xlsx(book, sheets=[{"name": "Void", "xml": sheet_xml(rows=[])}])
    with pytest.raises(ValueError, match="no data rows"):
        _rows_of(book)
    with pytest.raises(ValueError, match="no data rows"):
        list(xlsx_reader.iter_workbook(str(book)))


def test_explicitly_selected_empty_sheet_is_empty_with_note(tmp_path: Path) -> None:
    book = tmp_path / "book.xlsx"
    build_xlsx(
        book,
        sheets=[
            {"name": "Data", "xml": sheet_xml(rows=[row(1, [cell("A1", v="1")])])},
            {"name": "Empty", "xml": sheet_xml(rows=[])},
        ],
    )
    name, rows, member = _rows_of(book, sheet="Empty")
    assert name == "Empty"
    assert rows == []
    assert member == "book.xlsx!Empty (empty sheet, no data rows)"


def test_sheet_selection_by_name_and_index(tmp_path: Path) -> None:
    book = tmp_path / "book.xlsx"
    build_xlsx(
        book,
        sheets=[
            {"name": "Q1", "xml": sheet_xml(rows=[row(1, [cell("A1", v="1")])])},
            {"name": "Q2", "xml": sheet_xml(rows=[row(1, [cell("A1", v="2")])])},
            {"name": "Q3", "xml": sheet_xml(rows=[row(1, [cell("A1", v="3")])])},
        ],
    )
    assert _rows_of(book, sheet="Q3")[1] == [["3"]]
    assert _rows_of(book, sheet="q1")[1] == [["1"]]  # unique case-insensitive match
    assert _rows_of(book, sheet=2)[1] == [["2"]]  # 1-based workbook order
    with pytest.raises(ValueError, match="no sheet named"):
        _rows_of(book, sheet="nope")
    with pytest.raises(ValueError, match="out of range"):
        _rows_of(book, sheet=4)
    with pytest.raises(ValueError, match="not a bool"):
        _rows_of(book, sheet=True)


def test_ambiguous_case_insensitive_sheet_names_refused(tmp_path: Path) -> None:
    book = tmp_path / "twin.xlsx"
    build_xlsx(
        book,
        sheets=[
            {"name": "Sheet1", "xml": sheet_xml(rows=[row(1, [cell("A1", v="1")])])},
            {"name": "SHEET1", "xml": sheet_xml(rows=[row(1, [cell("A1", v="2")])])},
        ],
    )
    with pytest.raises(ValueError, match="matches multiple sheets"):
        _rows_of(book, sheet="sheet1")


def test_forty_sheet_sprawl_names_and_dedup(tmp_path: Path) -> None:
    """R5 F18's 40-sheet workbook: 40 datasets, deterministically named, deduped."""
    book = tmp_path / "workbook.xlsx"
    sheets = [
        {"name": f"Region {n} Sales", "xml": sheet_xml(rows=[
            row(1, [sstr("A1", 0), sstr("B1", 1)]),
            row(2, [cell(f"A{n}", v=str(n)), cell(f"B{n}", v=f"{n}.5")]),
        ])}
        for n in range(1, 41)
    ]
    sheets.append({"name": "Empty", "xml": sheet_xml(rows=[])})
    build_xlsx(book, sheets=sheets, shared_strings=[plain_si("region"), plain_si("amount")])

    entries = [(name, list(rows)) for name, rows, _ in xlsx_reader.iter_workbook(str(book))]
    assert len(entries) == 40
    assert [name for name, _ in entries] == [f"Region {n} Sales" for n in range(1, 41)]
    assert entries[0][1] == [["region", "amount"], ["1", "1.5"]]
    assert entries[39][1] == [["region", "amount"], ["40", "40.5"]]

    names = xlsx_reader.sheet_dataset_names([name for name, _ in entries], "wb")
    assert len(names) == 40
    assert names[0] == "wb_Region_1_Sales" and names[39] == "wb_Region_40_Sales"
    for dataset in names:
        assert 1 <= len(dataset) <= 64
        assert dataset == dataset.strip(".")
    assert len(set(names)) == len(names)


def test_dataset_name_rules_mirror_validate_name(tmp_path: Path) -> None:
    """Sanitize, truncate to 64, case-insensitive dedupe (the lake registry is
    case-insensitive) with _2/_3 suffixes — and every name the lake would accept."""
    names = xlsx_reader.sheet_dataset_names(["Q1", "Q2", "Q1", "q1", "Tab/Weird*Name"], "book")
    assert names == ["book_Q1", "book_Q2", "book_Q1_2", "book_q1_3", "book_Tab_Weird_Name"]

    long_sheet = "s" * 80
    (only,) = xlsx_reader.sheet_dataset_names([long_sheet], "b")
    assert len(only) == 64 and only.startswith("b_s")
    first, second = xlsx_reader.sheet_dataset_names([long_sheet, long_sheet], "b")
    assert len(first) == 64 and len(second) == 64 and first != second

    from studio.datalake import DataLake

    for name in names + [only, first, second]:
        assert DataLake._validate_name(name) == name


# --------------------------------------------------------------------- determinism


def test_same_file_same_sheets_rows_and_names_every_run(tmp_path: Path) -> None:
    """Item 3: same file -> same sheet datasets, same row order, same names."""
    book = tmp_path / "stable.xlsx"
    build_xlsx(
        book,
        sheets=[
            {"name": "Alpha", "xml": sheet_xml(rows=[
                row(1, [sstr("A1", 0), sstr("B1", 1)]),
                row(2, [cell("A2", v="1"), cell("B2", v="45292", s=STYLE_BUILTIN_DATE)]),
            ])},
            {"name": "Empty", "xml": sheet_xml(rows=[])},
            {"name": "Beta", "xml": sheet_xml(rows=[row(1, [istr("A1", "x"), istr("B1", "y")])])},
        ],
        shared_strings=[plain_si("n"), plain_si("d")],
        styles_xml=styles_with_date(),
    )
    run1 = [(n, list(r), m) for n, r, m in xlsx_reader.iter_workbook(str(book))]
    run2 = [(n, list(r), m) for n, r, m in xlsx_reader.iter_workbook(str(book))]
    assert run1 == run2
    assert [entry[0] for entry in run1] == ["Alpha", "Beta"]

    header1, rows1, member1 = tabular_io.iter_rows(str(book))
    header2, rows2, member2 = tabular_io.iter_rows(str(book))
    assert (header1, list(rows1), member1) == (header2, list(rows2), member2)


def test_load_rows_counts_total_rows_beyond_the_cap(tmp_path: Path) -> None:
    book = tmp_path / "capped.xlsx"
    build_xlsx(
        book,
        sheets=[{"name": "S", "xml": sheet_xml(
            rows=[row(i, [cell(f"A{i}", v=str(i))]) for i in range(1, 11)])}],
    )
    rows, total, member = tabular_io.load_rows(str(book), max_rows=3)
    assert len(rows) == 3 and total == 10
    assert member == "capped.xlsx!S"


# --------------------------------------------------------------------- detection / corruption


def test_is_xlsx_is_content_based(tmp_path: Path) -> None:
    good = tmp_path / "renamed.bin"  # extension lies: still a spreadsheet
    build_xlsx(good, sheets=[{"name": "S", "xml": sheet_xml(rows=[row(1, [cell("A1", v="1")])])}])
    assert xlsx_reader.is_xlsx(str(good)) is True

    plain = tmp_path / "plain.csv"
    plain.write_text("a,b\n1,2\n", encoding="utf-8")
    assert xlsx_reader.is_xlsx(str(plain)) is False

    import zipfile as zf

    csv_zip = tmp_path / "csv.zip"
    with zf.ZipFile(csv_zip, "w") as archive:
        archive.writestr("data.csv", "a,b\n1,2\n")
    assert xlsx_reader.is_xlsx(str(csv_zip)) is False

    docx_like = tmp_path / "doc.docx"  # OOXML but not a spreadsheet
    with zf.ZipFile(docx_like, "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        )
        archive.writestr("word/document.xml", "<w:document/>")
    assert xlsx_reader.is_xlsx(str(docx_like)) is False


def test_corrupt_refs_and_corrupt_xml_are_refused(tmp_path: Path) -> None:
    bad_ref = tmp_path / "badref.xlsx"
    build_xlsx(bad_ref, sheets=[{"name": "S", "xml": sheet_xml(
        rows=['<row r="1"><c r="AAAA1"><v>1</v></c></row>'])}])
    with pytest.raises(ValueError, match="corrupt cell reference"):
        _rows_of(bad_ref)

    off_grid = tmp_path / "grid.xlsx"
    build_xlsx(off_grid, sheets=[{"name": "S", "xml": sheet_xml(
        rows=['<row r="1"><c r="XFE1"><v>1</v></c></row>'])}])  # beyond Excel's XFD
    with pytest.raises(ValueError, match="grid limits"):
        _rows_of(off_grid)

    broken = tmp_path / "broken.xlsx"
    build_xlsx(broken, sheets=[{"name": "S", "xml": "<worksheet><sheetData><row"}])
    with pytest.raises(ValueError, match="corrupt XML"):
        _rows_of(broken)


def test_out_of_range_shared_string_refused(tmp_path: Path) -> None:
    book = tmp_path / "sst.xlsx"
    build_xlsx(book, sheets=[{"name": "S", "xml": sheet_xml(
        rows=[row(1, [sstr("A1", 7)])])}],
        shared_strings=[plain_si("only-one")])
    with pytest.raises(ValueError, match="out of range"):
        _rows_of(book)
