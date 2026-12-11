"""studio/dupes.py — standalone duplicate-payment screening for raw AP files.

Wave 2 (R5 item 9): the layered duplicate-payment engine (credit-memo
reversal pairing first, exact (vendor, abs(amount)) grouping, then fuzzy
OCR-variant matching — normalized-invoice Levenshtein <= 1 with a +/-3%
amount tolerance inside a 30-day invoice-date window) previously fired only
through the full accounting-harness routing (find_cols detection,
sub-domain routing, nine gates). ``studio check --dupes <file>`` runs JUST
that scan on a raw AP CSV — pre-integration, without registering the file
in the lake:

* columns are DETECTED with the harness's own ``find_cols`` conventions
  (case-insensitive exact names, then substrings, in header order — the
  header plays the role ``profile.columns`` plays in the gate), or
* MAPPED explicitly with ``--columns '{"vendor": ..., "amount": ...,
  "invoice": ..., "date": ...}'`` (any subset; a mapped column must exist
  in the header, ``null`` disables a role).

Output parity (locked by test): the scan numbers — clusters, exposure,
fuzzy pair count, pair evidence, reversal pairs — are IDENTICAL to what
the full harness routing produces for the same rows, modulo the routing
fields (dataset name, sub-domain routing, SAB 99 materiality scaling) that
only exist end-to-end. The engine itself is NOT duplicated: this module
calls the public wrapper
``services.accounting_harness.harness.scan_duplicate_payments``.

Determinism: fixed detection order, sorted evidence, no timestamps — the
same CSV always produces the same report.

stdlib + existing platform deps only; no new dependencies.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from services.accounting_harness.harness import scan_duplicate_payments

__all__ = [
    "detect_duplicate_columns",
    "read_ap_csv",
    "run_duplicate_scan",
    "render_duplicate_report",
]

#: Explicit-mapping roles accepted by ``--columns`` (and the report keys).
MAPPING_KEYS = ("vendor", "amount", "invoice", "date")

# find_cols tuple tables mirrored VERBATIM from the accounting harness's
# duplicate-payment gate (evaluate_quality_gates gate 7 +
# compute_real_data_findings section 3) so a lake-registered file and the
# standalone screen resolve the same columns.
_VENDOR_EXACT = ("vendor_id", "vendor", "supplier_id", "lifnr", "customer_id", "kunnr")
_VENDOR_SUBSTR = ("vendor", "supplier", "lifnr", "kunnr")
# Corporate T&E expense reports have no vendor dimension: the claiming
# EMPLOYEE is the counterparty for duplicate-disbursement detection.
_EMPLOYEE_EXACT = ("employee_id", "employee_no")
_EMPLOYEE_SUBSTR = ("employee_id", "employee_no")
_AMOUNT_EXACT = ("invoice_amount", "amount", "dmbtr", "wrbtr", "payable_balance", "debit", "credit")
_AMOUNT_SUBSTR = ("invoice_amount", "amount", "dmbtr", "wrbtr", "payable")
_INVOICE_EXACT = ("invoice_id", "invoice_no", "invoice_number", "xblnr")
_INVOICE_SUBSTR = ("invoice_id", "invoice_no", "xblnr", "invoice")
_VOUCHER_EXACT = (
    "je_id", "je_header_id", "journal_id", "journal_entry_id", "voucher_id", "voucher_no",
    "belnr", "tranid", "txnid", "expense_report_id", "recon_line_id", "asset_id",
    "contract_id", "payroll_voucher_id", "ic_voucher_id", "pcard_voucher_id", "doc_id", "entry_id",
)
_VOUCHER_SUBSTR = (
    "je_id", "je_header", "voucher", "journal_id", "belnr", "tranid", "txnid",
    "expense_report_id", "recon_line_id", "asset_id", "contract_id",
)
# Invoice-date resolution order: invoice_date -> document_date ->
# expense_date -> posting_date/budat (the gate's next() chain).
_DATE_STEPS = (
    (("invoice_date",), ("invoice_date",)),
    (("document_date",), ("document_date",)),
    (("expense_date",), ("expense_date",)),
    (("posting_date", "budat"), ("posting_date", "budat")),
)


def _find_cols(columns: list[str], exact_names: tuple[str, ...], substrings: tuple[str, ...] = ()) -> list[str]:
    """The harness's find_cols over a header: exact (lower-cased) names or substrings, in order."""
    matched: list[str] = []
    for column in columns:
        lowered = column.lower()
        if lowered in exact_names or any(part in lowered for part in substrings):
            matched.append(column)
    return matched


def detect_duplicate_columns(
    columns: list[str], mapping: dict[str, Any] | None = None
) -> dict[str, str | None]:
    """Resolve the scan's four columns from a header + optional explicit mapping.

    ``mapping`` keys must be a subset of :data:`MAPPING_KEYS`; values are a
    header column name or ``None`` to disable that role (``None`` OVERRIDES
    detection — an operator can force the fuzzy layer off by mapping
    ``"invoice": null``). Unknown keys or columns not in the header raise
    ValueError. Returns ``{"vendor", "amount", "invoice", "date"}`` with
    ``None`` for roles the harness conventions cannot find (vendor/amount
    are required by :func:`run_duplicate_scan`; invoice/date are optional
    engine inputs).
    """
    header = list(columns)
    overrides: dict[str, str | None] = {}
    for key, value in (mapping or {}).items():
        if key not in MAPPING_KEYS:
            raise ValueError(
                f"column mapping keys must be a subset of {list(MAPPING_KEYS)}, got {key!r}"
            )
        if value is not None and value not in header:
            raise ValueError(
                f"mapped column {value!r} for role {key!r} is not in the file header: {header}"
            )
        overrides[key] = value

    vendor_cols = _find_cols(header, _VENDOR_EXACT, _VENDOR_SUBSTR) or _find_cols(
        header, _EMPLOYEE_EXACT, _EMPLOYEE_SUBSTR
    )
    amount_cols = _find_cols(header, _AMOUNT_EXACT, _AMOUNT_SUBSTR)
    # Disbursement amount = invoice-side only (exclude PO / goods-receipt
    # companions so the scan keys on what was actually billed).
    disb_cols = [
        column for column in amount_cols
        if not column.lower().startswith(("po_", "grn_", "goods_receipt"))
    ] or amount_cols
    invoice_cols = (
        _find_cols(header, _INVOICE_EXACT, _INVOICE_SUBSTR)
        or _find_cols(header, _VOUCHER_EXACT, _VOUCHER_SUBSTR)
    )
    date_col = next(
        (
            column
            for step in _DATE_STEPS
            for column in _find_cols(header, step[0], step[1])
            if column
        ),
        None,
    )

    detected = {
        "vendor": vendor_cols[0] if vendor_cols else None,
        "amount": disb_cols[0] if disb_cols else None,
        "invoice": invoice_cols[0] if invoice_cols else None,
        "date": date_col,
    }
    return {role: overrides.get(role, detected[role]) for role in MAPPING_KEYS}


def read_ap_csv(path: str | Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Read a raw CSV (utf-8-sig, DictReader) — the pre-integration path never touches the lake.

    Raises ValueError for a missing/undistinct header (the same discipline
    as the CLI's prediction reader).
    """
    file = Path(path)
    if not file.is_file():
        raise ValueError(f"duplicate-payment screening file not found: {path}")
    with file.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(
                "duplicate-payment screening requires a CSV with a distinct header row"
            )
        header = list(reader.fieldnames)
        rows = [dict(row) for row in reader]
    return header, rows


def run_duplicate_scan(
    header: list[str], rows: list[dict[str, Any]], mapping: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Detect (or map) the columns and run the layered duplicate-payment scan.

    The report carries the same objects the full-harness routing reports:
    cluster count, exposure, fuzzy pair count, pair evidence and credit-memo
    reversal pairs (identical for identical rows — locked by test); the
    ``columns`` block records how the scan was keyed.
    """
    columns = detect_duplicate_columns(header, mapping)
    if not columns["vendor"] or not columns["amount"]:
        raise ValueError(
            "duplicate-payment screening needs a counterparty column (vendor/supplier/"
            f"employee) and an amount column; detected {columns} — pass --columns to map "
            "them explicitly"
        )
    scan = scan_duplicate_payments(
        rows, columns["vendor"], columns["amount"], columns["invoice"], columns["date"]
    )
    clusters = scan["clusters"]
    exposure = sum(cluster["exposure"] for cluster in clusters)
    return {
        "columns": {role: columns[role] for role in MAPPING_KEYS},
        "rows_scanned": len(rows),
        "duplicate_cluster_count": len(clusters),
        "duplicate_exposure_amount": round(exposure, 2),
        "fuzzy_duplicate_pair_count": scan["fuzzy_pair_count"],
        "credit_memo_reversal_count": len(scan["reversal_pairs"]),
        "clusters": [
            {
                "vendor": cluster["vendor"],
                "label": cluster["label"],
                "invoices": list(cluster["invoices"]),
                "exposure": round(cluster["exposure"], 2),
            }
            for cluster in clusters
        ],
        "pair_evidence": scan["pair_evidence"],
        "reversal_pairs": scan["reversal_pairs"],
    }


def render_duplicate_report(report: dict[str, Any]) -> str:
    """Deterministic human rendering of a duplicate-payment scan report."""
    columns = report["columns"]
    lines = [
        f"duplicate-payment scan: {report['duplicate_cluster_count']} cluster(s), "
        f"exposure ${report['duplicate_exposure_amount']:,.2f}"
        + (f" over {report['rows_scanned']} rows" if report["rows_scanned"] else ""),
        "columns: "
        + ", ".join(f"{role}={columns[role]}" for role in MAPPING_KEYS if columns[role]),
    ]
    if report["clusters"]:
        for cluster in report["clusters"]:
            lines.append(
                f"- {cluster['label']}: exposure ${cluster['exposure']:,.2f}"
            )
        for pair in report["pair_evidence"]:
            lines.append(
                f"  pair {pair['invoice_a']} vs {pair['invoice_b']}: "
                f"{pair['match_pattern']} (amounts {pair['amount_a']:,.2f}/{pair['amount_b']:,.2f}, "
                f"{pair['amount_delta_pct']}% apart"
                + (
                    f", {pair['date_gap_days']} days apart)"
                    if pair.get("date_gap_days") is not None
                    else ")"
                )
            )
    else:
        lines.append(
            "no unreversed duplicate counterparty disbursements detected"
            + (
                f"; {report['credit_memo_reversal_count']} credit-memo reversal pair(s) "
                "correctly separated"
                if report["credit_memo_reversal_count"]
                else ""
            )
        )
    if report["reversal_pairs"]:
        lines.append("credit-memo reversal pairs excluded: " + "; ".join(report["reversal_pairs"]))
    return "\n".join(lines) + "\n"
