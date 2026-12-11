"""Wave 2 lake batch — Item 3: standalone duplicate-payment packaging.

Verified fact (R5 item 9): the exact engine — layer 0 credit-memo reversal
pairing (+X vs -X never counts as a duplicate), layer 1 exact
(vendor, abs(amount)) grouping, layer 2 fuzzy OCR-variant matching
(normalized-invoice Levenshtein <= 1, +/-3% amount tolerance, 30-day
invoice-date window) — previously fired only through the FULL accounting
harness routing with find_cols detection. ``studio check --dupes <file>``
runs the layered scan on a RAW AP CSV: no lake registration, no routing;
columns detected with the harness's find_cols conventions or mapped
explicitly via ``--columns``. The engine is not duplicated — the CLI goes
through the public wrapper
``services.accounting_harness.harness.scan_duplicate_payments``.

Locked here:

* an INV-100/INV-100O pair flags ONE cluster with exposure; the harness's
  own negative controls (lev-1 pairs outside the 3% amount tolerance /
  outside the 30-day window) stay unmatched;
* the scan numbers are IDENTICAL to the full-harness routing result for the
  same rows, modulo the routing-only fields;
* the file is never registered in the lake;
* credit-memo reversals are excluded (cluster-free, exit 0) and the exact
  layer still catches identical (vendor, amount) pairs;
* explicit ``--columns`` mapping works and validates; missing
  counterparty/amount columns fail loudly; ``check --file`` still requires
  ``--target`` (regression);
* determinism: the same file always produces the same JSON.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from studio.cli import main as cli_main
from studio.datalake import DataLake

# The acceptance AP register: the INV-100/INV-100O OCR pair (0.2% amount
# delta, 8 days apart) plus the harness's own negative controls —
# INV-7731/7732 (edit distance 1 but a 500% amount delta) and INV-8845/8846
# (0.2% amount delta but 48 days apart) must NOT match (test_16 mirrors).
_AP_ROWS: list[dict] = [
    {"invoice_number": "INV-100", "vendor_id": "VEND-1", "vendor_name": "Acme Corp",
     "invoice_date": "2026-03-02", "invoice_amount": 1000.00},
    {"invoice_number": "INV-100O", "vendor_id": "VEND-1", "vendor_name": "Acme Corp",
     "invoice_date": "2026-03-10", "invoice_amount": 1002.00},
    {"invoice_number": "INV-7731", "vendor_id": "VEND-2", "vendor_name": "Beta Ltd",
     "invoice_date": "2026-03-04", "invoice_amount": 5000.00},
    {"invoice_number": "INV-7732", "vendor_id": "VEND-2", "vendor_name": "Beta Ltd",
     "invoice_date": "2026-03-05", "invoice_amount": 30000.00},
    {"invoice_number": "INV-8845", "vendor_id": "VEND-3", "vendor_name": "Gamma Inc",
     "invoice_date": "2026-03-03", "invoice_amount": 12000.00},
    {"invoice_number": "INV-8846", "vendor_id": "VEND-3", "vendor_name": "Gamma Inc",
     "invoice_date": "2026-04-20", "invoice_amount": 12150.00},
    {"invoice_number": "INV-9107", "vendor_id": "VEND-4", "vendor_name": "Delta LLC",
     "invoice_date": "2026-03-06", "invoice_amount": 3320.40},
    {"invoice_number": "INV-9108", "vendor_id": "VEND-4", "vendor_name": "Delta LLC",
     "invoice_date": "2026-03-07", "invoice_amount": 4105.75},
]
_AP_HEADER = ["invoice_number", "vendor_id", "vendor_name", "invoice_date", "invoice_amount"]


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


def _write_csv(path: Path, rows: list[dict], header: list[str] | None = None) -> Path:
    header = header or list(rows[0])
    lines = [",".join(header)]
    lines += [
        ",".join("" if row.get(column) is None else str(row.get(column)) for column in header)
        for row in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _cli_json(tmp_path: Path, csv: Path, *extra: str) -> tuple[int, dict]:
    """Run ``check --dupes --json`` and capture the parsed payload."""
    import contextlib
    import io

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli_main(
            ["check", "--dupes", str(csv), "--json", "--root", str(tmp_path / "lake"), *extra]
        )
    return code, json.loads(out.getvalue())


# ---------------------------------------------------------------------------
# the acceptance: INV-100/INV-100O flags one cluster, lookalikes stay unmatched
# ---------------------------------------------------------------------------


def test_inv100_ocr_pair_flags_one_cluster_with_exposure(tmp_path: Path) -> None:
    csv = _write_csv(tmp_path / "ap.csv", _AP_ROWS, _AP_HEADER)
    lake_root = tmp_path / "lake"

    import contextlib
    import io

    human = io.StringIO()
    with contextlib.redirect_stdout(human):
        code = cli_main(["check", "--dupes", str(csv), "--root", str(lake_root)])
    assert code == 2  # suspected duplicate clusters ARE a data problem (check convention)
    text = human.getvalue()
    assert "1 cluster(s)" in text
    assert "INV-100 vs INV-100O" in text
    assert "ocr-variant" in text
    assert "exposure $1,002.00" in text
    assert "vendor=vendor_id, amount=invoice_amount" in text  # find_cols detection shown

    code, payload = _cli_json(tmp_path, csv)
    assert code == 2
    assert payload["columns"] == {
        "vendor": "vendor_id", "amount": "invoice_amount",
        "invoice": "invoice_number", "date": "invoice_date",
    }
    assert payload["rows_scanned"] == 8
    assert payload["duplicate_cluster_count"] == 1
    assert payload["duplicate_exposure_amount"] == 1002.0
    assert payload["fuzzy_duplicate_pair_count"] == 1
    assert payload["credit_memo_reversal_count"] == 0
    (cluster,) = payload["clusters"]
    assert cluster["vendor"] == "VEND-1"
    assert cluster["invoices"] == ["INV-100", "INV-100O"]
    assert cluster["exposure"] == 1002.0
    (pair,) = payload["pair_evidence"]
    assert pair == {
        "vendor": "VEND-1",
        "invoice_a": "INV-100",
        "invoice_b": "INV-100O",
        "amount_a": 1000.0,
        "amount_b": 1002.0,
        "amount_delta_pct": 0.2,
        "date_gap_days": 8,
        "match_pattern": "ocr-variant",
    }

    # negative controls (mirror test_16's): the amount-only lookalike
    # (INV-7731/7732, 500% apart) and the date-window-only lookalike
    # (INV-8845/8846, 48 days apart) stay unmatched.
    evidence_text = json.dumps(payload)
    assert "INV-7731" not in evidence_text and "INV-7732" not in evidence_text
    assert "INV-8845" not in evidence_text and "INV-8846" not in evidence_text

    # works WITHOUT registering the file in the lake: nothing was ingested
    assert DataLake(root=lake_root).list_datasets() == []


def test_scan_output_identical_to_full_harness_routing_modulo_fields(tmp_path: Path) -> None:
    """Parity with the full engine path: the same rows through the
    orchestrator's AR/AP routing produce the same scan numbers — cluster
    count, exposure, fuzzy pair count, reversal count, cluster labels and
    pair evidence — while the routing-only fields (sub-domain, SAB 99
    materiality scaling) simply do not exist on the standalone report."""
    from services.orchestrator_service.orchestrator import (
        HarnessOrchestrator,
        OrchestrationRequest,
    )

    csv = _write_csv(tmp_path / "ap.csv", _AP_ROWS, _AP_HEADER)
    _, standalone = _cli_json(tmp_path, csv)

    response = HarnessOrchestrator().orchestrate(
        OrchestrationRequest(dataset_name="ap_register", rows=_AP_ROWS)
    )
    harness = response.primary_harness
    assert harness.sub_domain == "accounts_receivable_payable_and_reconciliation"
    finding = {f.finding_id: f for f in harness.real_data_findings}[
        "acct_finding_duplicate_invoices_and_reversals"
    ]
    routed = finding.metric_value
    assert standalone["duplicate_cluster_count"] == routed["duplicate_cluster_count"] == 1
    assert standalone["duplicate_exposure_amount"] == routed["duplicate_exposure_amount"]
    assert standalone["fuzzy_duplicate_pair_count"] == routed["fuzzy_duplicate_pair_count"]
    assert standalone["credit_memo_reversal_count"] == routed["credit_memo_reversal_count"]
    assert [c["label"] for c in standalone["clusters"]] == routed["duplicate_clusters"]
    assert standalone["pair_evidence"] == routed["duplicate_pair_evidence"]
    # the routed gate fails on the same evidence (the promoted gate path)
    gate = {g.gate_id: g for g in harness.gate_results}["duplicate_invoice_or_payment"]
    assert gate.passed is False
    assert gate.evidence["fuzzy_duplicate_pair_count"] == standalone["fuzzy_duplicate_pair_count"]


def test_credit_memos_exclude_and_exact_layer_catches_identical_pairs(tmp_path: Path) -> None:
    rows = [
        # the same invoice keyed twice at the same amount: layer-1 exact pair
        # (the pair-evidence pattern is "exact" only when the invoice numbers
        # themselves are equal — near-miss numbers relabel as OCR variants)
        {"invoice_number": "INV-200", "vendor_id": "VEND-1",
         "invoice_date": "2026-03-02", "invoice_amount": 500.00},
        {"invoice_number": "INV-200", "vendor_id": "VEND-1",
         "invoice_date": "2026-03-02", "invoice_amount": 500.00},
        {"invoice_number": "INV-200R", "vendor_id": "VEND-1",
         "invoice_date": "2026-03-03", "invoice_amount": -500.00},  # credit-memo reversal
    ]
    csv = _write_csv(tmp_path / "mixed.csv", rows)
    code, payload = _cli_json(tmp_path, csv)
    assert code == 2
    assert payload["duplicate_cluster_count"] == 1
    assert payload["duplicate_exposure_amount"] == 500.0
    assert payload["credit_memo_reversal_count"] == 1
    assert payload["reversal_pairs"] == ["VEND-1:$500.00 (INV-200 vs INV-200R)"]
    (pair,) = payload["pair_evidence"]
    assert pair["invoice_a"] == "INV-200" and pair["invoice_b"] == "INV-200"
    assert pair["match_pattern"] == "exact"

    # a lone credit-memo reversal (nothing unreversed) is cluster-free -> exit 0
    clean = _write_csv(tmp_path / "reversal.csv", rows[::2])
    code, payload = _cli_json(tmp_path, clean)
    assert code == 0
    assert payload["duplicate_cluster_count"] == 0
    assert payload["credit_memo_reversal_count"] == 1


def test_duplicate_scan_is_deterministic(tmp_path: Path) -> None:
    csv = _write_csv(tmp_path / "ap.csv", _AP_ROWS, _AP_HEADER)
    import contextlib
    import io

    runs = []
    for _ in range(2):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli_main(["check", "--dupes", str(csv), "--json", "--root", str(tmp_path / "lake")])
        runs.append(out.getvalue())
    assert runs[0] == runs[1]


# ---------------------------------------------------------------------------
# column mapping, validation, and the --target regression
# ---------------------------------------------------------------------------


def test_explicit_column_mapping_overrides_detection(tmp_path: Path) -> None:
    rows = [
        {"payee": "VEND-1", "amt": "1000.00", "ref": "INV-100", "dt": "2026-03-02"},
        {"payee": "VEND-1", "amt": "1002.00", "ref": "INV-100O", "dt": "2026-03-10"},
    ]
    csv = _write_csv(tmp_path / "odd.csv", rows)
    # unmapped: no harness-convention column names -> loud failure
    import contextlib
    import io

    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        code = cli_main(["check", "--dupes", str(csv), "--root", str(tmp_path / "lake")])
    assert code == 1
    assert "counterparty column" in err.getvalue()

    mapping = '{"vendor": "payee", "amount": "amt", "invoice": "ref", "date": "dt"}'
    code, payload = _cli_json(tmp_path, csv, "--columns", mapping)
    assert code == 2
    assert payload["columns"] == {"vendor": "payee", "amount": "amt", "invoice": "ref", "date": "dt"}
    assert payload["duplicate_cluster_count"] == 1
    assert payload["duplicate_exposure_amount"] == 1002.0

    # mapping validation: unknown role and unknown column both fail loudly
    for bad, marker in (
        ('{"counterparty": "payee"}', "must be a subset"),
        ('{"vendor": "not_a_column"}', "not in the file header"),
    ):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = cli_main(
                ["check", "--dupes", str(csv), "--columns", bad, "--root", str(tmp_path / "lake")]
            )
        assert code == 1
        assert marker in err.getvalue()


def test_check_file_still_requires_target(tmp_path: Path) -> None:
    """Regression for the shared `check` surface: --target moved from argparse
    to handler validation (so --dupes can omit it), but --file/--name still
    refuse to run without it."""
    csv = _write_csv(tmp_path / "plain.csv", [{"a": 1, "b": 2}])
    import contextlib
    import io

    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        code = cli_main(["check", "--file", str(csv), "--root", str(tmp_path / "lake")])
    assert code == 1
    assert "--target is required" in err.getvalue()
