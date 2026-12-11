"""Programmatic .xlsx fixture builder for the Wave 1 xlsx tests.

Writes minimal-but-valid OOXML packages with ``zipfile`` — NO openpyxl here
either, keeping the test suite as dependency-free as the reader it tests.
Every fixture is a plain zip of XML parts assembled from the same four
parts a real workbook uses ([Content_Types].xml, _rels/.rels,
xl/workbook.xml + rels, xl/worksheets/sheetN.xml, optionally
xl/sharedStrings.xml and xl/styles.xml).

Adversarial members (duplicate names, traversal names, DTD parts, bombs)
are appended through ``extra_members`` — a list of (name, bytes) pairs that
may repeat names on purpose.
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

CONTENT_TYPES_TMPL = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
{overrides}</Types>
"""

WORKBOOK_TMPL = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
{workbook_pr}<sheets>{sheet_tags}</sheets>
</workbook>
"""

PKG_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>
"""

SHARED_STRINGS_TMPL = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{count}" uniqueCount="{count}">{items}</sst>
"""

STYLES_WITH_DATE_TMPL = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<numFmts count="{numfmt_count}">{numfmts}</numFmts>
<cellXfs count="4">
<xf numFmtId="0" xfId="0"/>
<xf numFmtId="{custom_date_id}" xfId="0"/>
<xf numFmtId="14" xfId="0"/>
<xf numFmtId="2" xfId="0"/>
</cellXfs>
</styleSheet>
"""

#: style indexes inside STYLES_WITH_DATE_TMPL (cellXfs order)
STYLE_GENERAL = 0
STYLE_CUSTOM_DATE = 1
STYLE_BUILTIN_DATE = 2
STYLE_PLAIN_DECIMAL = 3

CUSTOM_DATE_FMT_ID = 164
CUSTOM_DATE_CODE = "yyyy\\-mm\\-dd"


def cell(ref: str, v: str | None = None, t: str | None = None, s: int | None = None,
         is_xml: str | None = None) -> str:
    """One <c> element. v=raw <v> text, t=cell type, s=style index, is_xml=inline <is> body."""
    attrs = f' r="{ref}"'
    if t:
        attrs += f" t={quoteattr(t)}"
    if s is not None:
        attrs += f' s="{s}"'
    if is_xml is not None:
        return f"<c{attrs}><is>{is_xml}</is></c>"
    if v is None:
        return f"<c{attrs}/>"
    return f"<c{attrs}><v>{v}</v></c>"


def sstr(ref: str, index: int, s: int | None = None) -> str:
    return cell(ref, v=str(index), t="s", s=s)


def istr(ref: str, text: str, s: int | None = None) -> str:
    return cell(ref, t="inlineStr", is_xml=f"<t>{escape(text)}</t>", s=s)


def row(ref: int, cells: list[str]) -> str:
    return f'<row r="{ref}">' + "".join(cells) + "</row>"


def rich_si(*runs: str) -> str:
    """A shared-string entry with rich-text runs <r><t>..</t></r>* (concatenated)."""
    body = "".join(f"<r><t>{escape(run)}</t></r>" for run in runs)
    return f"<si>{body}</si>"


def plain_si(text: str) -> str:
    return f"<si><t>{escape(text)}</t></si>"


def sheet_xml(rows: list[str] | None = None, merges: list[str] | None = None,
              trailing: str = "") -> str:
    body = "<sheetData>" + "".join(rows or []) + "</sheetData>"
    if merges:
        cells = "".join(f'<mergeCell ref="{ref}"/>' for ref in merges)
        body += f'<mergeCells count="{len(merges)}">{cells}</mergeCells>'
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{body}{trailing}</worksheet>"
    )


def build_xlsx(
    path: str | Path,
    sheets: list[dict],
    shared_strings: list[str] | None = None,
    styles_xml: str | None = None,
    date1904: bool = False,
    extra_members: list[tuple[str, bytes]] | None = None,
) -> Path:
    """Write a minimal xlsx workbook.

    ``sheets``: list of dicts with keys ``name`` and ``xml`` (the worksheet
    part body — use :func:`sheet_xml`), or ``raw`` for full member bytes.
    ``shared_strings``: list of already-built <si> bodies (see plain_si/rich_si).
    ``styles_xml``: full styles part body (see STYLES_WITH_DATE_TMPL) or None.
    ``extra_members``: (name, bytes) pairs appended verbatim — duplicates and
    hostile names are intentional here (the security tests rely on them).
    """
    path = Path(path)
    overrides = []
    rels = []
    sheet_tags = []
    for i in range(1, len(sheets) + 1):
        overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType='
            '"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
        rels.append(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/'
            f'officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
        )
    rid = len(sheets) + 1
    if shared_strings is not None:
        overrides.append(
            '<Override PartName="/xl/sharedStrings.xml" ContentType='
            '"application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        )
        rels.append(
            f'<Relationship Id="rId{rid}" Type="http://schemas.openxmlformats.org/'
            f'officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
        )
        rid += 1
    if styles_xml is not None:
        overrides.append(
            '<Override PartName="/xl/styles.xml" ContentType='
            '"application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        )
        rels.append(
            f'<Relationship Id="rId{rid}" Type="http://schemas.openxmlformats.org/'
            f'officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        )
    for i, spec in enumerate(sheets, 1):
        sheet_tags.append(
            f"<sheet name={quoteattr(spec['name'])} sheetId=\"{i}\" r:id=\"rId{i}\"/>"
        )
    content_types = CONTENT_TYPES_TMPL.format(overrides="\n".join(overrides))
    workbook_pr = '<workbookPr date1904="1"/>' if date1904 else ""
    workbook = WORKBOOK_TMPL.format(
        workbook_pr=workbook_pr, sheet_tags="".join(sheet_tags)
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(rels)
        + "</Relationships>"
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", PKG_RELS)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        for i, spec in enumerate(sheets, 1):
            if "raw" in spec:
                zf.writestr(f"xl/worksheets/sheet{i}.xml", spec["raw"])
            else:
                zf.writestr(f"xl/worksheets/sheet{i}.xml", spec["xml"])
        if shared_strings is not None:
            sst = SHARED_STRINGS_TMPL.format(
                count=len(shared_strings), items="".join(shared_strings)
            )
            zf.writestr("xl/sharedStrings.xml", sst)
        if styles_xml is not None:
            zf.writestr("xl/styles.xml", styles_xml)
        for name, data in extra_members or []:
            zf.writestr(name, data)
    return path


def styles_with_date(custom_id: int = CUSTOM_DATE_FMT_ID, custom_code: str = CUSTOM_DATE_CODE) -> str:
    """A styles part: xf 0 = General, xf 1 = custom date format, xf 2 = builtin 14, xf 3 = 0.00."""
    return STYLES_WITH_DATE_TMPL.format(
        numfmt_count=1,
        numfmts=f'<numFmt numFmtId="{custom_id}" formatCode={quoteattr(custom_code)}/>',
        custom_date_id=custom_id,
    )
