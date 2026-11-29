"""Probe SODA export URLs for the accounting/vendor-payment validation round.

Verifies each candidate source downloads, reports the honest row count the
portal returns (SODA caps unauthenticated exports), and prints the header so
we can confirm the columns are payment/accounting-like. MEASUREMENT ONLY.

Run from repo root:
    python -m benchmark.real_data.accounting.probe_sources
"""
from __future__ import annotations

import csv
import io
import sys
import urllib.request

USER_AGENT = "Mozilla/5.0 (harness-real-data-validation)"

CANDIDATES = [
    (
        "chicago_payments",
        "https://data.cityofchicago.org/resource/s4vu-giwb.csv",
    ),
    (
        "fulton_county_vendor_payments",
        "https://data.fultoncountyga.gov/resource/mxhc-krcg.csv",
    ),
    (
        "cincinnati_vendor_payments",
        "https://data.cincinnati-oh.gov/resource/qrj9-83t8.csv",
    ),
    (
        "dallas_vendor_payments",
        "https://www.dallasopendata.com/resource/x5ih-idh7.csv",
    ),
]


def probe(url: str, limit: int) -> dict:
    full = f"{url}?$limit={limit}"
    req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = resp.read()
    text = data.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    header = next(reader, [])
    n_rows = sum(1 for _ in reader)
    return {
        "url": full,
        "bytes": len(data),
        "header": header,
        "rows_returned": n_rows,
    }


def main() -> None:
    for name, url in CANDIDATES:
        print(f"=== {name} ===")
        for limit in (100000, 50000, 5000):
            try:
                info = probe(url, limit)
            except Exception as exc:  # noqa: BLE001 - probe reports failures honestly
                print(f"  $limit={limit}: FAILED {type(exc).__name__}: {exc}")
                continue
            print(
                f"  $limit={limit}: OK  rows={info['rows_returned']}  "
                f"bytes={info['bytes']}  header={info['header']}"
            )
            # only try smaller limits if the big one was capped/failed
            if info["rows_returned"] >= limit:
                break
        sys.stdout.flush()


if __name__ == "__main__":
    main()
