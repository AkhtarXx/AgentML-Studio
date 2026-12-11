# Wave 1 xlsx Batch — Implementation Report
**Agent:** xlsx implementer · **Session:** ses_d9ad150b8ffeJiRxFiu9TvhjQa
**Worktree:** `C:\Users\hp\.local\share\opencode\worktree\e8bf76\impl-w1-xlsx` · **Commit:** `6810d85` "Wave 1 xlsx: stdlib xlsx reader, format-dispatch wiring, zip-security discipline" — 7 files, +2234/−12, working tree clean. No push, no merge.
**Status:** ✅ COMPLETE

---

## Files

| File | Change |
|---|---|
| `libs/harness_core/xlsx_reader.py` | **NEW** (~800 lines): pure-stdlib OOXML reader (zipfile + ElementTree) |
| `libs/harness_core/tabular_io.py` | xlsx dispatch in `iter_rows`/`load_rows` (`sheet=` param), shared `_resolve_header` helper; csv path byte-identical |
| `tests/test_xlsx_reader.py` | **NEW** — 25 tests (Item 1 + Item 3 determinism) |
| `tests/test_xlsx_ingest.py` | **NEW** — 18 tests (Item 2: end-to-end + security attack classes) |
| `tests/_xlsx_fixtures.py` | **NEW** — programmatic OOXML builder (zipfile-written, no openpyxl) |
| `studio/README.md`, `studio/docs/01_datalake.md` | honest format mentions (Item 3) |

**Untouched, verified by `git diff`:** `studio/datalake.py`, `studio/cli.py`, `studio/mcp_server.py`, the byte-pinned `register_url` call shape.

## Test counts (XML-verified)

| | total | passed | skipped | failures |
|---|---|---|---|---|
| **Before** | 1235 | 1223 | 12 | 0 |
| **After** | 1278 | 1266 | 12 | 0 |

+43 new tests, zero regressions (same 12 environment skips); `test_studio_security.py` and `test_wave0_lake.py` green throughout.

## Acceptance status

- **Item 1 — stdlib reader: DONE.** Shared + inline strings (rich-text runs concatenated, `rPh` phonetics excluded), numbers (integral doubles lose `.0`, csv parity), booleans, `t="str"/"e"/"d"` cells verbatim. Dates via style→numFmt (builtin 14–22/45–47 + custom code scan); 1900 epoch with the leap bug handled (serial 60 = Excel's fictitious 1900-02-29 → kept raw `"60"`, never fabricated; 1/59/61/25569/45292… all asserted); 1904 system supported; unknown formats/locale ids 23–36 keep the raw serial. Merged cells: anchor keeps the value, covered cells forced empty even when the XML smuggles values in, empty-anchored merges yield empty rows; merge bombs refused. Empty sheets skipped with the honest note riding the member string into `lake_source_member`. 40-sheet sprawl → 40 named datasets, deduped case-insensitively per `_validate_name` rules (every generated name asserted against `DataLake._validate_name`). Determinism asserted at reader and lake level (byte-identical `data_v1.csv` across registrations).
- **Item 2 — wiring + security: DONE.** Ingest path traced (`register_file → _register_stream → tabular_io.iter_rows`); xlsx flows through it with **zero datalake changes**, proven three ways: `DataLake.register_file`, `register_url` (monkeypatched download), and **full CLI** (`ingest --name ledger --file ledger.xlsx` exits 0). The R5 acceptance fires end-to-end: `"$1,200"/"(500)"/"50%"` text cells profile numeric and `PrepSession.suggest` emits the `parse_dirty_numeric` suggestion. Security per attack class: traversal/absolute/drive/backslash member names refused, duplicates refused, per-member + total caps (declared **and** actual-read, tested against lying headers), DTD/ENTITY refused in both whole-member and streaming paths (ElementTree expands internal entities — verified with a probe before implementing), no-extraction-to-disk proven with booby-trapped `ZipFile.extract*`. csv/zip paths regression-tested.
- **Item 3 — determinism + docs: DONE.** Same file → same sheets, names, row order, byte-identical stored CSV; docstrings cite R5 Item 6 (SAP→Excel persona, 60–100 h/mo, 40-sheet workbooks, the `$1,200/(500)/50%` examples); README/docs updated with no claims beyond the implementation. `openpyxl` appears in **one optional cross-validation test only** (already installed; not added to project deps).

## INTEGRATION TODO (for the lake agent — optional, none *required*)

Single-sheet ingest needs no datalake change (proven). The only missing nicety is automatic multi-sheet fan-out in **one** `register_file` call. Seam: `studio/datalake.py:1311` in `_register_stream`:

```python
if "sheet" not in load_kwargs and xlsx_reader.is_xlsx(path):
    return self._register_workbook_sheets(name, path, source, replace, target, load_kwargs)
header, stream, member = tabular_io.iter_rows(path, **load_kwargs)
```

where `_register_workbook_sheets` (~10 lines) loops `xlsx_reader.iter_workbook(path)` + `xlsx_reader.sheet_dataset_names(sheets, name)`, calling `self._register_stream(dataset, path, source, replace, target, {**load_kwargs, "sheet": sheet})` per sheet. Everything it needs is implemented, tested (the 40-sheet test does exactly this loop via the public API), and committed. Adjacent one-liners for other owners: CLI help at `cli.py:1328` still says "local csv/tsv/zip file"; MCP `_LOAD_KWARGS_SCHEMA` could expose `sheet` (both files are outside xlsx ownership).

## Drift vs spec (all documented in the module docstring)

- Detection is **content-based** (zip + `spreadsheetml` content type), so `.xlsm` data parts and extension-renamed workbooks parse too — macros are never executed (only the four data parts are read).
- The 1900 leap bug's "handling" = refusing to fabricate: serial 60 stays `"60"`; fractional `60.x` maps to the real 1900-02-28 (the day Excel's phantom covers). Time-only serials (<1) stay raw.
- Date rendering follows the **value** (midnight → ISO date, else ISO datetime, ms-rounded), not the display mask; display formats are never materialized.
- DTD refusal was added beyond the literal security list (justified: xlsx is untrusted XML and ET expands internal entities).

## Honest contradictions / limitations

- Each sheet costs two bounded XML passes (merge scan + row scan) plus a partial has-data scan — bounded by the size caps, documented.
- Merge coverage cap (1,048,576 cells/sheet) refuses pathological-but-conceivable huge merges.
- Registering a 40-sheet workbook runs the full harness 40× at ingest (the auto-harness behavior the spec required to flow through unchanged).
- An xlsx package that also contains `.csv` members routes to the xlsx path (content-type check wins) — pathological, deterministic.
- Shared strings and styles are loaded whole (inherent to the format); sheets stream row-by-row.

## Unfinished

Nothing in scope. The three adjacent-surface niceties (lake fan-out method, CLI help text, MCP `sheet` schema entry) are the INTEGRATION TODOs above for their owners.
