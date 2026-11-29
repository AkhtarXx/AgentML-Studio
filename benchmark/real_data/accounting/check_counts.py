"""Verify SODA count(*) URL encoding for all four datasets. Measurement aid only."""
from __future__ import annotations

import urllib.parse
import urllib.request

BASES = [
    "chicago_payments: https://data.cityofchicago.org/resource/s4vu-giwb.csv",
    "fulton_county_vendor_payments: https://data.fultoncountyga.gov/resource/mxhc-krcg.csv",
    "cincinnati_vendor_payments: https://data.cincinnati-oh.gov/resource/qrj9-83t8.csv",
    "dallas_vendor_payments: https://www.dallasopendata.com/resource/x5ih-idh7.csv",
]

for entry in BASES:
    name, base = entry.split(": ", 1)
    url = f"{base.split('?')[0]}?$select=" + urllib.parse.quote("count(*)")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        print(f"{name}: total_rows={lines[1] if len(lines) >= 2 else text[:100]!r}")
    except Exception as exc:
        print(f"{name}: FAILED {type(exc).__name__}: {exc}")
