"""REAL-DATA validation: government vendor-payment registers vs the harness.

Mission (real-accounting-agent): measure TRUE harness capability on REAL,
FULL-SIZE, publicly downloadable accounting / vendor-payment datasets.
MEASUREMENT ONLY — never mutates harness/service/lib/test code.

Reality note: public double-entry general-ledger data is essentially absent
from open-data portals. The realistic substitutes are GOVERNMENT VENDOR-PAYMENT
registers (who got paid, how much, when, by which department) — real
accounting-adjacent AP data. Four Socrata (SODA) portal exports are used.

MEMORY-BUDGETED PROTOCOL (integrator directive 2026-11-26, machine 16GB):
- All fresh harness runs use max_rows=30,000 (rows_seen still recorded
  honestly from the full export on disk).
- The Chicago Payments register OOM-crashes the accounting harness at ANY
  measured size (100k/50k/5k/500/100/20 rows — all observed) because the
  voucher-sequence gate materializes set(range(min,max)) over real voucher
  formats whose trailing numbers span ~10^11 (e.g. PV27232762143). Peak
  process RAM observed: 7.4GB. That crash is a MEASURED CAPABILITY LIMIT and
  is NOT re-attempted; instead a zero-allocation simulator replicates the
  gate's grouping arithmetic to predict fatality before every harness run.
- gc.collect() between datasets; strictly sequential; no >40MB downloads.

Per dataset, three variants are measured (same real data, same dataset name):
  - raw              : the natural portal CSV export (has a header row)
  - headerless_auto  : header line stripped -> col_1..col_N synthetic names
  - headerless_named : header line stripped -> real column names restored

Ground truth (stdlib, computed independently of the harness) anchors grading:
duplicate (vendor, |amount|) groups, Benford first-digit MAD/chi-square on
amounts, amount-parse rate, vendor/department cardinality, date parse rate.

Run from the repo root:
    python -m benchmark.real_data.accounting.run_validation
"""
from __future__ import annotations

import csv
import gc
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter

from benchmark.real_data.runner import (
    DEFAULT_MAX_ROWS,
    download,
    load_rows,
    save_json,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_JSON = os.path.normpath(os.path.join(HERE, "..", "accounting_validation.json"))
USER_AGENT = "Mozilla/5.0 (harness-real-data-validation)"

# Integrator directive 2026-11-26: keep peak RAM lean on the 16GB swarm box.
MAX_ROWS = 30_000

# Full-size exports already on disk (verified byte-exact against probe
# downloads). They are REUSED, not re-downloaded (no >40MB downloads).
PROBE_BYTES = {
    "chicago_payments": 8150680,           # 100k-row export (portal has 490,204 rows)
    "cincinnati_vendor_payments": 20169464,  # 100k-row export (portal has 1,262,298 rows)
    "dallas_vendor_payments": 29906733,     # 93,790 rows = ENTIRE dataset (verified)
}
# True dataset row counts verified live via SODA $select=count(*) on 2026-11-26.
PORTAL_COUNTS = {
    "chicago_payments": 490204,
    "fulton_county_vendor_payments": 235044,
    "cincinnati_vendor_payments": 1262298,
    "dallas_vendor_payments": 93790,
}

BENFORD_PROBS = {d: math.log10(1 + 1 / d) for d in range(1, 10)}
CHI2_CRIT_DF8_005 = 15.507  # chi-square critical value, df=8, alpha=0.05

# ---------------------------------------------------------------------------
# Dataset configuration (all SODA CSV exports; IDs verified via the portals'
# catalog APIs). Fulton downloads a 30k-row slice (~12MB) per the no->40MB rule.
# ---------------------------------------------------------------------------
DATASETS: list[dict] = [
    {
        "name": "chicago_payments",
        "url": "https://data.cityofchicago.org/resource/s4vu-giwb.csv?$limit=100000",
        "amount_col": "amount",
        "vendor_col": "vendor_name",
        "dept_col": "department_name",
        "invoice_col": None,
        "date_col": "check_date",
        "description": "City of Chicago vendor payments 1996-present (check date, voucher, department, contract, vendor, amount)",
    },
    {
        "name": "fulton_county_vendor_payments",
        "url": "https://data.fultoncountyga.gov/resource/mxhc-krcg.csv?$limit=30000",
        "amount_col": "amount",
        "vendor_col": "vendor_legal_name",
        "dept_col": "department_name",
        "invoice_col": "vendor_invoice_no",
        "date_col": "disb_date",
        "description": "Fulton County GA vendor payments 2014-present (invoice no/date, check no/status, object/fund codes, amounts)",
    },
    {
        "name": "cincinnati_vendor_payments",
        "url": "https://data.cincinnati-oh.gov/resource/qrj9-83t8.csv?$limit=100000",
        "amount_col": "amount",
        "vendor_col": "vendor_name",
        "dept_col": "dept_desc",
        "invoice_col": None,
        "date_col": "record_date",
        "description": "City of Cincinnati vendor payments FY2014-present (fund/account codes, check no, amounts)",
    },
    {
        "name": "dallas_vendor_payments",
        "url": "https://www.dallasopendata.com/resource/x5ih-idh7.csv?$limit=100000",
        "amount_col": "chksubtot",
        "vendor_col": "vendor",
        "dept_col": "department",
        "invoice_col": "invoicenumber",
        "date_col": "rundate",
        "description": (
            "City of Dallas vendor payments FY2019-present (invoice no/date, object groups, "
            "check subtotal as 'chksubtot' — a deliberately NON-semantic amount column name)"
        ),
    },
]

EXPECTED_BEHAVIORS = [
    "routes_to_accounting",
    "duplicate_payment_scan_fires",
    "benford_digit_test_fires",
    "amount_parsed_as_monetary",
    "vendor_department_dimension_visible",
]

# Faithful replication of the accounting harness's voucher-column selection
# (services/accounting_harness/harness.py lines 2112-2134 / 2005-2012), used
# ONLY to predict the fatal set(range(lo, hi)) materialization without
# allocating anything (zero-allocation safety pre-check).
VOUCHER_EXACT = {
    "je_id", "je_header_id", "journal_id", "journal_entry_id", "voucher_id",
    "voucher_no", "belnr", "tranid", "txnid", "expense_report_id",
    "recon_line_id", "asset_id", "contract_id", "payroll_voucher_id",
    "ic_voucher_id", "pcard_voucher_id", "doc_id", "entry_id",
}
VOUCHER_SUBSTR = (
    "je_id", "je_header", "voucher", "journal_id", "belnr", "tranid", "txnid",
    "expense_report_id", "recon_line_id", "asset_id", "contract_id",
)
ENTITY_TOKENS = ("entity_id", "entity_code", "bukrs", "company_code", "subsidiary")
PERIOD_EXACT = ("fiscal_period", "gjahr", "monat", "postingperiod")
PERIOD_SUBSTR = ("fiscal_period", "gjahr", "postingperiod")
# A span above this makes the gate's set(range(...)) exceed our RAM budget
# (~2M ints ≈ 150-200MB transient — comfortably under the 2GB limit).
SAFE_SPAN_LIMIT = 2_000_000
# The orchestrator truncates the findings/gates sample to 10k rows.
HARNESS_SAMPLE_CAP = 10_000

# Chicago's OOM is a MEASURED capability limit (observed 2026-11-26, 16GB box):
# every attempt crashed inside the accounting harness's voucher-gap gate.
CHICAGO_MEASURED_OOM = {
    "crash_site": (
        "services/accounting_harness/harness.py:1402 _voucher_sequence_gap_groups: "
        "set(range(lo + 1, hi)) materialized over real voucher-number formats"
    ),
    "attempts_crashed": [
        {"rows": 100000, "source": "validation run 1 (raw)"},
        {"rows": 50000, "source": "isolated repro"},
        {"rows": 100000, "source": "validation run 2 (raw)"},
        {"rows": 5000, "source": "crash probe"},
        {"rows": 500, "source": "crash probe"},
        {"rows": 100, "source": "crash probe"},
        {"rows": 20, "source": "crash probe"},
    ],
    "exception": "MemoryError",
    "peak_process_ram_gb": 7.4,
    "machine_ram_gb": 15.4,
    "note": (
        "Crash is span-driven, not row-count-driven: Chicago voucher keys like "
        "PV27232762143 have trailing numbers ~10^11 apart, so ANY group with >=5 "
        "numbered vouchers triggers a giant range-set; even a 20-row sample crashed."
    ),
    "headerless_auto_100k_survivor": {"routed_industry": "general", "seconds": 1.807},
    "ground_truth_100k": {
        "duplicate_vendor_amount_groups": 5293,
        "benford_first_digit_mad": 0.008919,
        "amount_parse_pct": 100.0,
        "vendor_cardinality": 24767,
    },
}


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def parse_amount(v) -> float | None:
    """Parse a real-world amount string (SODA gives plain '1234.56'/'-1234.56')."""
    if v is None:
        return None
    s = str(v).strip().strip("$").replace(",", "")
    if not s or s.lower() in {"nan", "null", "none"}:
        return None
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1]
    try:
        f = float(s)
    except ValueError:
        return None
    return -f if neg else f


def norm_vendor(v) -> str | None:
    if v is None:
        return None
    s = " ".join(str(v).upper().split())
    return s or None


def parse_date_ok(v) -> bool:
    if v is None:
        return False
    s = str(v).strip()
    if not s:
        return False
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            time.strptime(s[: len("2006-01-02T08:00:00")], fmt)
            return True
        except ValueError:
            continue
    return False


def strip_header(src: str, dst: str) -> None:
    """Create a headerless copy of a CSV (simulates a headerless ERP extract)."""
    with open(src, "rb") as f, open(dst, "wb") as out:
        f.readline()  # discard header line
        for chunk in iter(lambda: f.read(1 << 20), b""):
            out.write(chunk)


def robust_download(url: str, local: str, attempts: int = 4) -> None:
    """Download with retries; partial files are deleted between attempts."""
    last: Exception | None = None
    for i in range(attempts):
        try:
            download(url, local, timeout=300)
            return
        except Exception as exc:  # noqa: BLE001 — retried, then raised honestly
            last = exc
            log(f"  download attempt {i + 1}/{attempts} failed: {type(exc).__name__}: {exc}")
            try:
                if os.path.exists(local):
                    os.remove(local)
            except OSError:
                pass
            if i + 1 < attempts:
                time.sleep(15)
    assert last is not None
    raise last


def portal_total_rows(base_url: str) -> int | None:
    """Ask SODA for the true row count of the dataset (count(*) is a tiny query)."""
    count_url = f"{base_url.split('?')[0]}?$select=" + urllib.parse.quote("count(*)")
    try:
        req = urllib.request.Request(count_url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=90) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        return int(lines[1].strip('"').strip("'")) if len(lines) >= 2 else None
    except Exception as exc:
        log(f"  portal count query failed: {type(exc).__name__}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Zero-allocation voucher-gap fatality simulator (safety pre-check)
# ---------------------------------------------------------------------------
def _sim_clean_str(val) -> str:
    if val is None:
        return ""
    text = str(val).strip()
    if text.lower() in {"", "null", "none", "nan", "n/a", "-", "na"}:
        return ""
    return text


def voucher_gate_fatality(rows: list[dict], columns: list[str]) -> dict:
    """Replicate the accounting harness's voucher-sequence gate grouping
    WITHOUT materializing set(range(...)). Predicts whether running the
    accounting harness on these rows would attempt a giant allocation.

    Mirrors services/accounting_harness/harness.py:
      - voucher_cols = find_cols(VOUCHER_EXACT, VOUCHER_SUBSTR)[0]
      - entity/period cols, trailing-number regex, (entity|ALL, period|ALL)
        grouping, groups evaluated only when len(nums) >= 5
      - gates/findings see min(len(rows), 10k) rows (orchestrator truncation)
    """
    cols_lower = [c.lower() for c in columns]

    def find(exact, substr) -> list[str]:
        return [
            c
            for c, cl in zip(columns, cols_lower)
            if cl in exact or any(s in cl for s in substr)
        ]

    vcols = find(VOUCHER_EXACT, VOUCHER_SUBSTR)
    if not vcols:
        return {"voucher_col": None, "fatal": False, "evaluated_groups": 0,
                "worst_span": 0, "safe_span_limit": SAFE_SPAN_LIMIT}
    vcol = vcols[0]
    ecols = find(ENTITY_TOKENS, ENTITY_TOKENS)
    pcols = find(PERIOD_EXACT, PERIOD_SUBSTR)
    ecol = ecols[0] if ecols else None
    pcol = pcols[0] if pcols else None

    eff_rows = rows[:HARNESS_SAMPLE_CAP]  # gates/finding input after truncation
    groups: dict[tuple[str, str], set[int]] = {}
    for r in eff_rows:
        v = _sim_clean_str(r.get(vcol))
        if not v:
            continue
        m = re.search(r"(\d+)\s*$", v)
        if not m:
            continue
        ent = _sim_clean_str(r.get(ecol)) if ecol else ""
        per = _sim_clean_str(r.get(pcol)) if pcol else ""
        groups.setdefault((ent or "ALL", per or "ALL"), set()).add(int(m.group(1)))

    worst_span = 0
    evaluated = 0
    worst_group = None
    for key, nums in groups.items():
        if len(nums) < 5:
            continue
        evaluated += 1
        span = max(nums) - min(nums)
        if span > worst_span:
            worst_span = span
            worst_group = {"entity": key[0], "period": key[1],
                           "distinct_numbers": len(nums),
                           "min": min(nums), "max": max(nums), "span": span}
    return {
        "voucher_col": vcol,
        "entity_col": ecol,
        "period_col": pcol,
        "evaluated_groups": evaluated,
        "worst_span": worst_span,
        "worst_group": worst_group,
        "safe_span_limit": SAFE_SPAN_LIMIT,
        "fatal": worst_span > SAFE_SPAN_LIMIT,
    }


def span_ladder(rows: list[dict], columns: list[str], sizes: tuple[int, ...]) -> list[dict]:
    """Analytic crash-threshold ladder: worst voucher-group span per row count.
    Zero allocation — replaces the memory-starving empirical crash probes."""
    out = []
    for size in sizes:
        sim = voucher_gate_fatality(rows[:size], columns)
        out.append({
            "rows_submitted": size,
            "rows_seen_by_gate": min(size, HARNESS_SAMPLE_CAP),
            "voucher_col": sim["voucher_col"],
            "worst_span": sim["worst_span"],
            "predicted_fatal": sim["fatal"],
        })
    return out


# ---------------------------------------------------------------------------
# Ground truth (independent of the harness)
# ---------------------------------------------------------------------------
def benford_stats(amounts: list[float]) -> dict:
    mags = [abs(a) for a in amounts if abs(a) >= 1.0]
    n = len(mags)
    if n == 0:
        return {"n": 0}
    counts: Counter = Counter()
    for m in mags:
        s = f"{m:.6f}".lstrip("0.").lstrip("0")
        if s:
            d = int(s[0])
            if 1 <= d <= 9:
                counts[d] += 1
    total = sum(counts.values())
    if total == 0:
        return {"n": 0}
    mad = sum(abs(counts[d] / total - BENFORD_PROBS[d]) for d in range(1, 10)) / 9.0
    chi2 = sum(
        total * ((counts[d] / total - BENFORD_PROBS[d]) ** 2) / BENFORD_PROBS[d]
        for d in range(1, 10)
    )
    round_n = sum(1 for m in mags if m >= 100 and abs(m - round(m)) < 1e-6)
    return {
        "n": total,
        "first_digit_mad": round(mad, 6),
        "chi_square_df8": round(chi2, 2),
        "chi_square_exceeds_p05_crit": bool(chi2 > CHI2_CRIT_DF8_005),
        "nigrini_nonconformity_mad_gt_015": bool(mad > 0.015),
        "round_number_share_pct": round(100.0 * round_n / n, 2),
        "digit_distribution": {str(d): round(counts[d] / total, 4) for d in range(1, 10)},
    }


def duplicate_groups(rows: list[dict], vendor_col: str, amount_col: str) -> dict:
    """Exact (vendor, |amount|) duplicate grouping — mirrors the harness Layer-1 rule."""
    groups: Counter = Counter()
    parsed = 0
    for r in rows:
        v = norm_vendor(r.get(vendor_col))
        a = parse_amount(r.get(amount_col))
        if v is not None and a is not None:
            groups[(v, abs(a))] += 1
            parsed += 1
    dup = {k: c for k, c in groups.items() if c >= 2}
    return {
        "rows_with_vendor_and_amount": parsed,
        "distinct_vendor_amount_pairs": len(groups),
        "duplicate_group_count": len(dup),
        "rows_in_duplicate_groups": sum(dup.values()),
        "duplicate_row_share_pct": round(100.0 * sum(dup.values()) / parsed, 2) if parsed else 0.0,
    }


def duplicate_groups_with_invoice(rows, vendor_col, invoice_col, amount_col) -> dict:
    """Stricter (vendor, invoice, |amount|) triple — the classic double-payment key."""
    groups: Counter = Counter()
    parsed = 0
    for r in rows:
        v = norm_vendor(r.get(vendor_col))
        inv = r.get(invoice_col)
        a = parse_amount(r.get(amount_col))
        if v and inv and str(inv).strip() and a is not None:
            groups[(v, str(inv).strip(), abs(a))] += 1
            parsed += 1
    dup = {k: c for k, c in groups.items() if c >= 2}
    return {
        "rows_with_vendor_invoice_amount": parsed,
        "duplicate_triple_group_count": len(dup),
        "rows_in_duplicate_triples": sum(dup.values()),
    }


def ground_truth(rows: list[dict], ds: dict) -> dict:
    amount_col, vendor_col, dept_col = ds["amount_col"], ds["vendor_col"], ds["dept_col"]
    ok_amounts = [a for a in (parse_amount(r.get(amount_col)) for r in rows) if a is not None]
    vendors = {norm_vendor(r.get(vendor_col)) for r in rows}
    vendors.discard(None)
    depts = {norm_vendor(r.get(dept_col)) for r in rows}
    depts.discard(None)
    gt = {
        "rows_used": len(rows),
        "amount_parse_rate_pct": round(100.0 * len(ok_amounts) / len(rows), 3) if rows else 0.0,
        "vendor_cardinality": len(vendors),
        "department_cardinality": len(depts),
        "date_parse_rate_pct": round(
            100.0 * sum(1 for r in rows if parse_date_ok(r.get(ds["date_col"]))) / len(rows), 3
        ) if rows else 0.0,
    }
    sample = rows[:10000]  # mirrors the orchestrator's findings-sample truncation
    gt["benford_used_rows"] = benford_stats(ok_amounts)
    gt["benford_first10k"] = benford_stats(
        [a for a in (parse_amount(r.get(amount_col)) for r in sample) if a is not None]
    )
    gt["duplicates_used_rows"] = duplicate_groups(rows, vendor_col, amount_col)
    gt["duplicates_first10k"] = duplicate_groups(sample, vendor_col, amount_col)
    if ds.get("invoice_col"):
        gt["duplicates_invoice_triple_used_rows"] = duplicate_groups_with_invoice(
            rows, vendor_col, ds["invoice_col"], amount_col
        )
    return gt


# ---------------------------------------------------------------------------
# Harness execution with crash capture + fatal-run skipping
# ---------------------------------------------------------------------------
def safe_run_harness(dataset_name: str, rows: list[dict]) -> dict:
    """run_harness, but a harness crash is captured as a measurement instead of
    aborting. If the (path-normalized) traceback shows the crash happened
    INSIDE a specific industry harness, that is recorded as evidence of the
    routing decision (routing completes before payload build)."""
    import traceback

    from benchmark.real_data.runner import run_harness as _run

    try:
        return _run(dataset_name, rows)
    except Exception as exc:  # noqa: BLE001 — crashes are measurements too
        tb = traceback.format_exc()
        log(f"  [{dataset_name}] HARNESS CRASH: {type(exc).__name__}: {exc}")
        tb_norm = tb.replace("\\", "/")
        tb_tail = tb[-2000:]
        routed: str | None = None
        evidence = None
        for industry in ("accounting", "banking", "ecommerce", "healthcare", "hr",
                         "supply_chain", "timeseries"):
            if f"services/{industry}_harness" in tb_norm:
                routed = industry
                evidence = (
                    f"crash raised inside services/{industry}_harness during payload build — "
                    f"routing had already selected {industry}"
                )
                break
        return {
            "harness_crash": {"exception": f"{type(exc).__name__}: {exc}", "traceback_tail": tb_tail},
            "routed_industry": routed,
            "routed_industry_evidence": evidence,
            "routing_decision_industry": None,
            "sub_domain": None,
            "confidence": None,
            "row_count_in_profile": None,
            "column_count": None,
            "findings_rows_used": None,
            "gate_results_total": 0,
            "gate_failures": [],
            "findings": [],
            "what_to_ignore_matched": [],
            "agent_checklist_items": None,
            "seconds": None,
            "rows_submitted": len(rows),
        }


def skip_stub(rows: list[dict], reason: dict, routed: str | None = None,
              routed_evidence: str | None = None) -> dict:
    """Stub result for a harness run deliberately NOT executed because the
    zero-allocation simulator predicted a fatal allocation (measured OOM class)."""
    return {
        "harness_skipped": reason,
        "routed_industry": routed,
        "routed_industry_evidence": routed_evidence,
        "routing_decision_industry": None,
        "sub_domain": None,
        "confidence": None,
        "row_count_in_profile": None,
        "column_count": None,
        "findings_rows_used": None,
        "gate_results_total": 0,
        "gate_failures": [],
        "findings": [],
        "what_to_ignore_matched": [],
        "agent_checklist_items": None,
        "seconds": None,
        "rows_submitted": len(rows),
    }


# ---------------------------------------------------------------------------
# Behavior grading from the harness output
# ---------------------------------------------------------------------------
def _finding(result: dict, fid: str) -> dict | None:
    for f in result["findings"]:
        if f["finding_id"] == fid:
            return f
    return None


def _int_from_value(value_str: str, key: str) -> int | None:
    m = re.search(rf"'{key}': (\d+)", value_str)
    return int(m.group(1)) if m else None


def grade_variant(result: dict, gt: dict, ds: dict) -> dict:
    """Grade the 5 expected behaviors against ONE variant's harness output."""
    fids = {f["finding_id"] for f in result["findings"]}
    benford = _finding(result, "acct_finding_benford_and_thresholds")
    benford_n = _int_from_value(benford["value"], "sample_size") if benford else None
    dup = _finding(result, "acct_finding_duplicate_invoices_and_reversals")
    dup_clusters = _int_from_value(dup["value"], "duplicate_cluster_count") if dup else None
    gen_num = _finding(result, "gen_finding_numeric_summary")
    blob = json.dumps(result).lower()
    detail: dict[str, bool | str | None] = {}

    detail["routes_to_accounting"] = result.get("routed_industry") == "accounting"

    dup_gt = gt["duplicates_first10k"]
    detail["duplicate_payment_scan_fires"] = bool(
        dup and dup_clusters is not None and dup_clusters > 0 and dup_gt["duplicate_group_count"] > 0
    )
    if dup and dup_clusters == 0 and dup_gt["duplicate_group_count"] > 0:
        detail["duplicate_scan_note"] = "scan fired but reported 0 clusters despite real duplicate groups"

    detail["benford_digit_test_fires"] = bool(benford and benford_n and benford_n >= 100)

    amt_col = ds["amount_col"].lower()
    accounting_ok = bool(benford and benford_n and benford_n > 0) or bool(dup)
    general_ok = bool(gen_num and amt_col in gen_num["metric"].lower())
    detail["amount_parsed_as_monetary"] = bool(accounting_ok or general_ok)

    vendor_tok = ds["vendor_col"].lower().replace("_", "")
    dept_tok = ds["dept_col"].lower().replace("_", "")
    blob_nound = blob.replace("_", "").replace(" ", "")
    detail["vendor_department_dimension_visible"] = bool(
        vendor_tok in blob_nound or dept_tok in blob_nound
    )
    return detail


def variant_summary(result: dict) -> dict:
    return {
        "routed_industry": result.get("routed_industry"),
        "routed_industry_evidence": result.get("routed_industry_evidence"),
        "harness_crash": result.get("harness_crash"),
        "harness_skipped": result.get("harness_skipped"),
        "sub_domain": result.get("sub_domain"),
        "confidence": result.get("confidence"),
        "seconds": result.get("seconds"),
        "row_count_in_profile": result.get("row_count_in_profile"),
        "column_count": result.get("column_count"),
        "findings_rows_used": result.get("findings_rows_used"),
        "gate_failures": result.get("gate_failures", []),
        "findings": result.get("findings", []),
        "what_to_ignore_matched": result.get("what_to_ignore_matched", []),
        "agent_checklist_items": result.get("agent_checklist_items"),
    }


# ---------------------------------------------------------------------------
# Main per-dataset pipeline
# ---------------------------------------------------------------------------
def run_dataset(ds: dict, prior: dict | None) -> dict:
    name = ds["name"]
    local = os.path.join(DATA_DIR, f"{name}.csv")
    hl_path = os.path.join(DATA_DIR, f"{name}_headerless.csv")
    log(f"[{name}] starting: {ds['url']}")

    total_rows_on_portal = portal_total_rows(ds["url"]) or PORTAL_COUNTS.get(name)

    # Download policy: reuse verified full-size exports already on disk;
    # otherwise download (Fulton: fresh 30k-row slice, ~12MB).
    expected = PROBE_BYTES.get(name)
    if (
        expected
        and os.path.exists(local)
        and abs(os.path.getsize(local) - expected) <= 0.05 * expected
    ):
        log(f"[{name}] reusing existing complete download ({os.path.getsize(local):,} bytes)")
    else:
        if os.path.exists(local):
            log(f"[{name}] existing file is partial/absent from probe set ({os.path.getsize(local):,} bytes) — downloading")
        robust_download(ds["url"], local)
        log(f"[{name}] downloaded {os.path.getsize(local):,} bytes")

    # Variant 1: raw (natural header)
    rows, total_seen, member = load_rows(local, max_rows=MAX_ROWS)
    with open(local, "r", encoding="utf-8", errors="replace") as f:
        real_columns = [c.strip() for c in next(csv.reader([f.readline()]))]
    log(f"[{name}] rows_seen={total_seen:,} rows_used={len(rows):,} columns={real_columns}")

    safety = voucher_gate_fatality(rows, real_columns)
    log(f"[{name}] voucher-gate safety: {safety}")
    if safety["fatal"]:
        reason = {
            "reason": "predicted_fatal_voucher_gap_allocation",
            "simulation": safety,
            "explanation": (
                "accounting harness voucher-sequence gate would materialize "
                f"set(range(min,max)) of ~{safety['worst_span']:,} elements on real voucher "
                f"formats; measured to OOM the machine (peak 7.4GB). Run skipped to protect "
                "the swarm host."
            ),
        }
        routed = "accounting" if name == "chicago_payments" else None
        evidence = (
            "empirically measured: raw run crashed inside services/accounting_harness "
            "(voucher-gap gate) at full size — routing had selected accounting before the crash"
            if name == "chicago_payments" else None
        )
        raw = skip_stub(rows, reason, routed=routed, routed_evidence=evidence)
        log(f"[{name}] raw: SKIPPED (predicted fatal voucher-gap allocation)")
    else:
        raw = safe_run_harness(name, rows)
        raw.update(
            {
                "source_url": ds["url"],
                "member_file": member,
                "expected_industry": "accounting",
                "expected_notes": [ds["description"]],
            }
        )
        log(
            f"[{name}] raw: routed={raw.get('routed_industry')} crash={bool(raw.get('harness_crash'))} "
            f"seconds={raw.get('seconds')}"
        )
    raw.update({"source_url": ds["url"], "member_file": member,
                "rows_seen": total_seen, "rows_used": len(rows),
                "expected_industry": "accounting", "expected_notes": [ds["description"]]})

    # Ground truth from the same loaded rows
    gt = ground_truth(rows, ds)
    log(
        f"[{name}] ground truth: dup groups={gt['duplicates_used_rows']['duplicate_group_count']:,} "
        f"benford MAD={gt['benford_used_rows'].get('first_digit_mad')} "
        f"amount_parse={gt['amount_parse_rate_pct']}% vendors={gt['vendor_cardinality']:,}"
    )

    # Analytic crash-threshold ladder (zero allocation) for datasets whose
    # voucher gate is fatal; informative span stats for the others.
    ladder = None
    if safety["voucher_col"] is not None:
        ladder = span_ladder(
            rows, real_columns, (MAX_ROWS, 10_000, 5_000, 500, 100, 20)
        )
        log(f"[{name}] span ladder: {[(l['rows_submitted'], l['worst_span'], l['predicted_fatal']) for l in ladder]}")

    # Variant 2: headerless_auto (col_1..col_N)
    strip_header(local, hl_path)
    rows_a, seen_a, _ = load_rows(hl_path, max_rows=MAX_ROWS, has_header=False, synthetic_header=None)
    auto_cols = [f"col_{i + 1}" for i in range(len(real_columns))]
    safety_a = voucher_gate_fatality(rows_a, auto_cols)
    if safety_a["fatal"]:
        res_a = skip_stub(rows_a, {"reason": "predicted_fatal_voucher_gap_allocation",
                                   "simulation": safety_a})
        log(f"[{name}] headerless_auto: SKIPPED (predicted fatal)")
    else:
        res_a = safe_run_harness(name, rows_a)
        log(
            f"[{name}] headerless_auto: routed={res_a.get('routed_industry')} "
            f"crash={bool(res_a.get('harness_crash'))} seconds={res_a.get('seconds')}"
        )
    res_a.update({"rows_seen": seen_a, "rows_used": len(rows_a)})
    del rows_a
    gc.collect()

    # Variant 3: headerless_named (real column names restored)
    rows_n, seen_n, _ = load_rows(
        hl_path, max_rows=MAX_ROWS, has_header=False, synthetic_header=",".join(real_columns)
    )
    safety_n = voucher_gate_fatality(rows_n, real_columns)
    if safety_n["fatal"]:
        res_n = skip_stub(rows_n, {"reason": "predicted_fatal_voucher_gap_allocation",
                                   "simulation": safety_n})
        log(f"[{name}] headerless_named: SKIPPED (predicted fatal)")
    else:
        res_n = safe_run_harness(name, rows_n)
        log(
            f"[{name}] headerless_named: routed={res_n.get('routed_industry')} "
            f"crash={bool(res_n.get('harness_crash'))} seconds={res_n.get('seconds')}"
        )
    res_n.update({"rows_seen": seen_n, "rows_used": len(rows_n)})
    del rows_n
    gc.collect()

    del rows
    gc.collect()

    variants = {"raw": raw, "headerless_auto": res_a, "headerless_named": res_n}

    # Grade behaviors on every variant; caught/missed lists are graded on raw
    grades = {vn: grade_variant(vr, gt, ds) for vn, vr in variants.items()}
    raw_grades = grades["raw"]
    caught = [b for b in EXPECTED_BEHAVIORS if raw_grades.get(b)]
    missed = [b for b in EXPECTED_BEHAVIORS if not raw_grades.get(b)]

    notable: list[str] = []
    if total_rows_on_portal is not None:
        notable.append(
            f"Portal reports {total_rows_on_portal:,} total rows; this run used the first "
            f"{total_seen:,} exported rows (harness measured on {raw['rows_used']:,} of them "
            f"per the 30k memory-budget directive)."
        )
    else:
        notable.append("Portal total-count query failed; rows_seen is the honest exported row count.")
    b_used = gt["benford_used_rows"]
    if b_used.get("n"):
        notable.append(
            f"Ground-truth Benford on {b_used['n']:,} real amounts: first-digit MAD="
            f"{b_used['first_digit_mad']} (Nigrini nonconformity >0.015: "
            f"{b_used['nigrini_nonconformity_mad_gt_015']}), chi2(df8)={b_used['chi_square_df8']} "
            f"(>{CHI2_CRIT_DF8_005} p<0.05: {b_used['chi_square_exceeds_p05_crit']}), "
            f"round-number share={b_used['round_number_share_pct']}%."
        )
    d_used = gt["duplicates_used_rows"]
    notable.append(
        f"Ground truth: {d_used['duplicate_group_count']:,} duplicate (vendor,|amount|) groups covering "
        f"{d_used['rows_in_duplicate_groups']:,} rows ({d_used['duplicate_row_share_pct']}% of parsed rows) "
        f"across {d_used['distinct_vendor_amount_pairs']:,} distinct pairs — real registers contain many "
        f"legit-looking repeats (recurring billings), the classic duplicate-payment scan surface."
    )
    if "duplicates_invoice_triple_used_rows" in gt:
        t = gt["duplicates_invoice_triple_used_rows"]
        notable.append(
            f"Stricter (vendor, invoice, |amount|) triple: {t['duplicate_triple_group_count']:,} duplicate "
            f"groups covering {t['rows_in_duplicate_triples']:,} rows — same vendor+invoice+amount paid twice."
        )
    for vn in ("headerless_auto", "headerless_named"):
        g = grades[vn]
        if g["routes_to_accounting"] != grades["raw"]["routes_to_accounting"]:
            notable.append(
                f"Routing changes under {vn}: routed to {variants[vn].get('routed_industry')} "
                f"(raw: {variants['raw'].get('routed_industry')}) — column-name dependence."
            )
        lost = [b for b in EXPECTED_BEHAVIORS if grades["raw"].get(b) and not g.get(b)]
        if lost:
            notable.append(f"Behaviors LOST under {vn} vs raw: {', '.join(lost)}.")
    for vn, g in grades.items():
        note = g.pop("duplicate_scan_note", None)
        if note:
            notable.append(f"[{vn}] {note}.")

    # Voucher-gate findings
    if safety["voucher_col"] is not None:
        if safety["fatal"]:
            notable.append(
                f"HARNESS CANNOT PROCESS THIS DATASET via the accounting route: the voucher-sequence gate "
                f"({'column ' + safety['voucher_col']!r}) materializes a range-set of ~"
                f"{safety['worst_span']:,} elements on real voucher formats (worst group: "
                f"{safety['worst_group']}). Measured OOM peak 7.4GB on a 16GB machine; crashed empirically "
                f"at 100k/50k/5k/500/100/20 rows — row-count-independent. Raw run skipped by prediction; "
                f"see voucher_span_analysis for the analytic ladder."
            )
        else:
            notable.append(
                f"Voucher gate active on column {safety['voucher_col']!r}: worst sequence-group span "
                f"{safety['worst_span']:,} (within the safe materialization budget)."
            )
    else:
        notable.append(
            "No column matches the accounting harness's voucher-number tokens — the voucher-sequence "
            "gate/finding is skipped entirely for this dataset (gate blindness on real column naming)."
        )

    record = {
        "name": name,
        "description": ds["description"],
        "source_url": ds["url"],
        "portal_total_rows": total_rows_on_portal,
        "rows_seen": raw["rows_seen"],
        "rows_used": raw["rows_used"],
        "expected_industry": "accounting",
        "routed_industry": {vn: v.get("routed_industry") for vn, v in variants.items()},
        "routing_correct": {vn: v.get("routed_industry") == "accounting" for vn, v in variants.items()},
        "routing_evidence_for_skipped_or_crashed": {
            vn: v.get("routed_industry_evidence")
            for vn, v in variants.items()
            if v.get("routed_industry_evidence")
        },
        "expected_behaviors": EXPECTED_BEHAVIORS,
        "behaviors_caught": caught,
        "behaviors_missed": missed,
        "behavior_detail_per_variant": grades,
        "harness_runs_skipped": [vn for vn, v in variants.items() if v.get("harness_skipped")],
        "voucher_gate_safety": safety,
        "voucher_span_analysis": ladder,
        "prior_fullsize_measurement": prior,
        "seconds": {
            "raw": raw.get("seconds"),
            "headerless_auto": res_a.get("seconds"),
            "headerless_named": res_n.get("seconds"),
            "total": round(
                (raw.get("seconds") or 0) + (res_a.get("seconds") or 0) + (res_n.get("seconds") or 0), 3
            ),
        },
        "notable_findings": notable,
        "ground_truth": gt,
        "variants": {vn: variant_summary(v) for vn, v in variants.items()},
    }
    return record


def compact_prior(record: dict) -> dict:
    """Compact a previous full record into a prior-measurement summary."""
    gt = record.get("ground_truth", {})
    return {
        "rows_seen": record.get("rows_seen"),
        "rows_used": record.get("rows_used"),
        "routed_industry": record.get("routed_industry"),
        "seconds": record.get("seconds"),
        "behaviors_caught": record.get("behaviors_caught"),
        "behaviors_missed": record.get("behaviors_missed"),
        "ground_truth_highlights": {
            "duplicate_vendor_amount_groups": (gt.get("duplicates_used_rows") or {}).get("duplicate_group_count"),
            "benford_first_digit_mad": (gt.get("benford_used_rows") or {}).get("first_digit_mad"),
            "vendor_cardinality": gt.get("vendor_cardinality"),
            "amount_parse_pct": gt.get("amount_parse_rate_pct"),
        },
        "note": "full-size (100k-row) measurement taken 2026-11-25/26 before the 30k memory-budget directive",
    }


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    # Preserve prior measurements (full-size runs from earlier attempts) and
    # historical errors for honesty.
    historical_errors: list[dict] = []
    prior_records: dict[str, dict] = {}
    if os.path.exists(OUT_JSON):
        try:
            with open(OUT_JSON, encoding="utf-8") as f:
                prev = json.load(f)
            historical_errors = list(prev.get("errors", [])) + list(prev.get("historical_errors", []))
            for r in prev.get("datasets", []):
                if r.get("variants") and (r.get("seconds") or {}).get("raw") is not None:
                    prior_records[r["name"]] = compact_prior(r)
        except Exception as exc:  # noqa: BLE001
            log(f"could not load previous JSON: {exc}")
    # Chicago's full-size outcome is the measured OOM (no successful prior run).
    prior_records["chicago_payments"] = {
        "fullsize_outcome": CHICAGO_MEASURED_OOM,
        "note": "full-size raw run crashed (MemoryError) in the accounting harness voucher-gap gate",
    }

    results: list[dict] = []
    errors: list[dict] = []
    for ds in DATASETS:
        try:
            record = run_dataset(ds, prior_records.get(ds["name"]))
            results.append(record)
        except Exception as exc:  # noqa: BLE001 — record failures honestly
            import traceback

            log(f"[{ds['name']}] FAILED: {exc}")
            errors.append(
                {"name": ds["name"], "source_url": ds["url"], "error": f"{type(exc).__name__}: {exc}",
                 "traceback_tail": traceback.format_exc()[-1500:]}
            )
        gc.collect()
        # incremental save so a crash never loses completed measurements
        save_json(OUT_JSON, {"domain": "accounting", "agent": "real-accounting-agent",
                             "datasets": results, "errors": errors,
                             "historical_errors": historical_errors, "summary": {}})

    # ---- summary ----
    route_decisions = [
        (vn, r)
        for r in results
        for vn in r["routing_correct"]
    ]
    # All variant decisions count; skipped-fatal variants (routed_industry=None)
    # count as routing-incorrect and are separately listed in
    # harness_runs_skipped_fatal so readers can see why.
    attempted = list(route_decisions)
    n_route = len(attempted)
    n_route_correct = sum(1 for _, ok in attempted if ok)
    raw_route_correct = sum(1 for r in results if r["routing_correct"].get("raw"))
    n_exp = sum(len(r["expected_behaviors"]) for r in results)
    n_caught = sum(len(r["behaviors_caught"]) for r in results)
    all_seconds = [
        s
        for r in results
        for s in (r["seconds"]["raw"], r["seconds"]["headerless_auto"], r["seconds"]["headerless_named"])
        if s is not None
    ]
    n_variant_runs = sum(len(r["variants"]) for r in results)
    n_skipped = sum(len(r.get("harness_runs_skipped", [])) for r in results)
    surprises: list[str] = []
    for r in results:
        if "raw" in (r.get("harness_runs_skipped") or []):
            surprises.append(
                f"{r['name']}: accounting harness CANNOT process this real register — voucher-gap gate "
                f"would allocate a ~{r['voucher_gate_safety']['worst_span']:,}-element range-set (measured "
                f"OOM, peak 7.4GB); raw run skipped by analytic prediction after empirical crashes at "
                f"100k/50k/5k/500/100/20 rows."
            )
        for n in r["notable_findings"]:
            if "Behaviors LOST" in n or "Routing changes" in n:
                surprises.append(f"{r['name']}: {n}")
        if r["name"] == "dallas_vendor_payments" and "benford_digit_test_fires" in r["behaviors_missed"]:
            surprises.append(
                f"{r['name']}: routed to accounting yet Benford/duplicate/monetary scans all MISSED — "
                f"amount column 'chksubtot' does not match the harness's monetary-column name tokens."
            )
    summary = {
        "routing_accuracy_all_variants": round(n_route_correct / n_route, 4) if n_route else None,
        "routing_accuracy_raw": round(raw_route_correct / len(results), 4) if results else None,
        "behavior_recall_raw": round(n_caught / n_exp, 4) if n_exp else None,
        "behaviors_caught_total": n_caught,
        "behaviors_expected_total": n_exp,
        "harness_variant_runs": n_variant_runs,
        "harness_runs_skipped_fatal": n_skipped,
        "avg_seconds_per_harness_run": round(sum(all_seconds) / len(all_seconds), 3) if all_seconds else None,
        "total_seconds_harness": round(sum(all_seconds), 3),
        "measured_oom_limit": CHICAGO_MEASURED_OOM,
        "surprises": surprises,
    }
    save_json(OUT_JSON, {"domain": "accounting", "agent": "real-accounting-agent",
                         "datasets": results, "errors": errors,
                         "historical_errors": historical_errors, "summary": summary})
    log(f"Saved {OUT_JSON} with {len(results)} datasets, {len(errors)} errors.")


if __name__ == "__main__":
    main()
